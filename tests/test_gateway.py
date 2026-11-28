"""Test request routing, readiness, and worker failure boundaries."""

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import AnyHttpUrl

from inference_server.api.app import create_app
from inference_server.api.config import GatewayConfig


@pytest.mark.parametrize(
    ("model_id", "host", "version", "status", "media_type", "output"),
    [
        ("helmet", "om-worker", "3", 200, "application/json", b'{"boxes":  []}\n'),
        ("mask", "torch-worker", "2", 200, "application/octet-stream", b"\x00\x01\xff"),
        (
            "mask",
            "torch-worker",
            "2",
            422,
            "text/plain; charset=utf-8",
            b"invalid image",
        ),
    ],
)
def test_forwards_native_response(
    gateway_config: GatewayConfig,
    model_id: str,
    host: str,
    version: str,
    status: int,
    media_type: str,
    output: bytes,
) -> None:
    """Forward the request and preserve the worker's response.

    Parameters
    ----------
    gateway_config
        Validated gateway configuration.
    model_id
        Requested public model ID.
    host
        Expected worker host.
    version
        Expected model version.
    status
        Worker response status.
    media_type
        Worker response content type.
    output
        Native worker response payload.
    """

    def worker(request: httpx.Request) -> httpx.Response:
        """Verify bytes, destination, and content type sent to the worker.

        Parameters
        ----------
        request
            Outbound inference request.

        Returns
        -------
        httpx.Response
            Representative worker response.
        """
        assert request.method == "POST"
        assert request.url.host == host
        assert (
            request.url.path == f"/internal/models/{model_id}/versions/{version}/infer"
        )
        assert request.headers["content-type"] == "image/png"
        assert request.content == b"image bytes"
        return httpx.Response(
            status, content=output, headers={"Content-Type": media_type}
        )

    with TestClient(
        create_app(gateway_config, transport=httpx.MockTransport(worker))
    ) as client:
        response = client.post(
            f"/v1/vision/{model_id}/infer",
            content=b"image bytes",
            headers={"Content-Type": "image/png"},
        )

    assert response.status_code == status
    assert response.headers["content-type"] == media_type
    assert response.content == output


@pytest.mark.parametrize(
    ("model_id", "media_type", "image", "status"),
    [
        ("unknown", "image/png", b"image", 404),
        ("helmet", "application/json", b"{}", 415),
        ("helmet", "image/jpeg", b"", 400),
    ],
)
def test_rejects_invalid_requests(
    gateway_config: GatewayConfig,
    model_id: str,
    media_type: str,
    image: bytes,
    status: int,
) -> None:
    """Reject invalid inputs without contacting a worker.

    Parameters
    ----------
    gateway_config
        Validated gateway configuration.
    model_id
        Requested model ID.
    media_type
        Request content type.
    image
        Request body.
    status
        Expected HTTP error status.
    """

    def unexpected_request(request: httpx.Request) -> httpx.Response:
        """Fail if an invalid request is dispatched.

        Parameters
        ----------
        request
            Unexpected worker request.

        Raises
        ------
        AssertionError
            A request reached the worker.
        """
        raise AssertionError(f"Unexpected request to {request.url}")

    app = create_app(gateway_config, transport=httpx.MockTransport(unexpected_request))
    with TestClient(app) as client:
        response = client.post(
            f"/v1/vision/{model_id}/infer",
            content=image,
            headers={"Content-Type": media_type},
        )
    assert response.status_code == status


def test_catalog_uses_matching_worker_version(gateway_config: GatewayConfig) -> None:
    """Publish only the readiness reported for the active model release.

    Parameters
    ----------
    gateway_config
        Validated gateway configuration.
    """

    def worker(request: httpx.Request) -> httpx.Response:
        """Return an active on-demand model or a stale loaded version.

        Parameters
        ----------
        request
            Worker readiness request.

        Returns
        -------
        httpx.Response
            Readiness payload for the selected worker.
        """
        assert request.url.path == "/internal/state"
        if request.url.host == "om-worker":
            state = {"model_id": "helmet", "version": "1", "availability": "ready"}
        else:
            state = {"model_id": "mask", "version": "2", "availability": "cold"}
        return httpx.Response(200, json={"models": [state]})

    with TestClient(
        create_app(gateway_config, transport=httpx.MockTransport(worker))
    ) as client:
        response = client.get("/v1/models")
    assert response.json() == {
        "data": [
            {
                "id": "helmet",
                "version": "3",
                "task": "detection",
                "availability": "unavailable",
            },
            {
                "id": "mask",
                "version": "2",
                "task": "segmentation",
                "availability": "cold",
            },
        ]
    }


def test_catalog_survives_worker_failures(gateway_config: GatewayConfig) -> None:
    """Keep catalog entries visible during transport and response failures.

    Parameters
    ----------
    gateway_config
        Validated gateway configuration.
    """

    def worker(request: httpx.Request) -> httpx.Response:
        """Simulate an offline worker and a malformed status response.

        Parameters
        ----------
        request
            Worker readiness request.

        Returns
        -------
        httpx.Response
            Malformed readiness response from the reachable worker.

        Raises
        ------
        httpx.ConnectError
            The selected worker is offline.
        """
        if request.url.host == "om-worker":
            raise httpx.ConnectError("offline", request=request)
        return httpx.Response(200, content=b"not json")

    with TestClient(
        create_app(gateway_config, transport=httpx.MockTransport(worker))
    ) as client:
        response = client.get("/v1/models")
    assert response.status_code == 200
    assert [entry["availability"] for entry in response.json()["data"]] == [
        "unavailable",
        "unavailable",
    ]


def test_worker_timeout_and_disconnect(gateway_config: GatewayConfig) -> None:
    """Bound worker requests and distinguish timeout from unavailability.

    Parameters
    ----------
    gateway_config
        Validated gateway configuration.
    """
    gateway_config.service.request_timeout_seconds = 0.02

    async def worker(request: httpx.Request) -> httpx.Response:
        """Simulate one stalled worker and one refused connection.

        Parameters
        ----------
        request
            Outbound inference request.

        Returns
        -------
        httpx.Response
            The late response from the stalled worker.

        Raises
        ------
        httpx.ConnectError
            The selected worker refused the connection.
        """
        if request.url.host == "om-worker":
            raise httpx.ConnectError("offline", request=request)
        await asyncio.sleep(1)
        return httpx.Response(200)

    with TestClient(
        create_app(gateway_config, transport=httpx.MockTransport(worker))
    ) as client:
        headers = {"Content-Type": "image/jpeg"}
        unavailable = client.post(
            "/v1/vision/helmet/infer", content=b"image", headers=headers
        )
        timeout = client.post(
            "/v1/vision/mask/infer", content=b"image", headers=headers
        )
    assert unavailable.status_code == 503
    assert timeout.status_code == 504
    assert unavailable.headers["X-Request-ID"] != timeout.headers["X-Request-ID"]


class LoopbackWorker(BaseHTTPRequestHandler):
    """Minimal local HTTP worker for testing the real outbound client."""

    def do_POST(self) -> None:
        """Echo the request bytes from the expected worker endpoint."""
        if self.path != "/internal/models/helmet/versions/3/infer":
            self.send_error(404)
            return
        image = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        self.wfile.write(image)


def test_real_http_worker(gateway_config: GatewayConfig) -> None:
    """Send image bytes through an actual loopback HTTP connection.

    Parameters
    ----------
    gateway_config
        Validated gateway configuration.
    """
    with ThreadingHTTPServer(("127.0.0.1", 0), LoopbackWorker) as worker:
        thread = Thread(
            target=worker.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            gateway_config.service.workers["om"] = AnyHttpUrl(
                f"http://127.0.0.1:{worker.server_port}"
            )
            with TestClient(create_app(gateway_config)) as client:
                response = client.post(
                    "/v1/vision/helmet/infer",
                    content=b"\x00\xffimage",
                    headers={"Content-Type": "image/jpeg"},
                )
        finally:
            worker.shutdown()
            thread.join()
    assert response.status_code == 200
    assert response.content == b"\x00\xffimage"
