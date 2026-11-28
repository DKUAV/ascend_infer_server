"""Test worker residency and failure handling without an Ascend device."""

import asyncio
from collections.abc import AsyncIterator
from functools import partial
from pathlib import Path
from time import sleep
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.types import Receive, Scope, Send

from inference_server.api.app import create_app
from inference_server.api.config import GatewayConfig, ModelProfile
from inference_server.logger import logger
from inference_server.worker.app import create_worker_app
from inference_server.worker.contracts import (
    ModelArtifact,
    Prediction,
    WorkerConfig,
    WorkerError,
)
from inference_server.worker.device import DeviceWorker


class FakeBackend:
    """Simulate memory pressure and track model allocations."""

    def __init__(self) -> None:
        """Initialize a device with 100 bytes of capacity."""
        self.used = 0
        self.loads: list[str] = []

    def load(self, artifact: ModelArtifact) -> "FakeModel":
        """Allocate one fake model and account for its resident bytes."""
        self.loads.append(artifact.artifact.name)
        self.used += artifact.load_bytes
        return FakeModel(self, artifact.load_bytes)

    def free_bytes(self) -> int:
        """Report the unallocated capacity of the fake device."""
        return 100 - self.used

    def reclaim_cache(self) -> None:
        """The fake allocator releases memory immediately."""

    def close(self) -> None:
        """Verify that the worker released every loaded model."""
        assert self.used == 0


class FakeModel:
    """Return native image bytes or simulate an inference error."""

    def __init__(self, backend: FakeBackend, size: int) -> None:
        """Track the owning backend and allocation size."""
        self.backend = backend
        self.size = size

    def predict(self, image: bytes) -> Prediction:
        """Echo the payload unless a test injects an execution error."""
        if image == b"fail":
            raise RuntimeError("device failure for this model")
        if image == b"slow":
            sleep(0.1)
        return Prediction(image, "application/octet-stream")

    def close(self) -> None:
        """Return the allocation to the simulated device."""
        self.backend.used -= self.size


@pytest.fixture
def worker_config(tmp_path: Path) -> WorkerConfig:
    """Configure two models competing for device memory."""
    sample = tmp_path / "sample.png"
    sample.write_bytes(b"warmup")
    return WorkerConfig(
        runtime="om",
        headroom_bytes=10,
        models={
            name: ModelArtifact(
                version="1",
                artifact=Path(name),
                sample=sample,
                adapter="unused:fake",
                load_bytes=50,
            )
            for name in ("a", "b")
        },
    )


def test_on_demand_evicts_idle_models(worker_config: WorkerConfig) -> None:
    """Warm each model once and evict it only when the next load needs space."""
    backend = FakeBackend()
    with TestClient(create_worker_app(worker_config, lambda: backend)) as client:
        for name in ("a", "b"):
            prefix = f"/internal/models/{name}/versions/1"
            result = client.put(f"{prefix}/residency", json={"residency": "on_demand"})
            assert result.status_code == 200
            for image in (b"first", b"second"):
                response = client.post(f"{prefix}/infer", content=image)
                assert response.status_code == 200
                assert response.content == image
        states = client.get("/internal/state").json()["models"]
        assert [state["availability"] for state in states] == ["cold", "ready"]
    assert backend.loads == ["a", "b"]


def test_memory_pressure_preserves_resident_model(worker_config: WorkerConfig) -> None:
    """Reject a new load when an existing model is pinned."""
    backend = FakeBackend()
    with TestClient(create_worker_app(worker_config, lambda: backend)) as client:
        for name, status in (("a", 200), ("b", 503)):
            result = client.put(
                f"/internal/models/{name}/versions/1/residency",
                json={"residency": "resident"},
            )
            assert result.status_code == status
        states = client.get("/internal/state").json()["models"]
        assert [state["availability"] for state in states] == ["ready", "unavailable"]
        assert client.get("/healthz").status_code == 200


def test_post_load_memory_pressure_does_not_exhaust_reloads(
    worker_config: WorkerConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep a release retryable when actual allocation temporarily exceeds its profile.

    Parameters
    ----------
    worker_config
        Worker configured to allow no retries after an actual model failure.
    monkeypatch
        Simulate the device's larger-than-profiled allocations.
    """
    worker_config.max_reloads = 0
    worker_config.models["a"].workspace_bytes = 20
    backend = FakeBackend()
    normal_load = backend.load

    def oversized_load(artifact: ModelArtifact) -> FakeModel:
        """Allocate more memory than the admission check reserved.

        Parameters
        ----------
        artifact
            Configured model allocation budget.

        Returns
        -------
        FakeModel
            Loaded model with a larger actual footprint.
        """
        return normal_load(artifact.model_copy(update={"load_bytes": 80}))

    worker = DeviceWorker(worker_config, lambda: backend)
    try:
        worker.set_residency("a", "1", "on_demand")
        with monkeypatch.context() as patch:
            patch.setattr(backend, "load", oversized_load)
            for _ in range(2):
                with pytest.raises(WorkerError):
                    worker.predict("a", "1", b"image", float("inf"))
                assert backend.used == 0
        assert worker.predict("a", "1", b"image", float("inf")).body == b"image"
        assert backend.loads == ["a", "a", "a"]
    finally:
        worker.close()


@pytest.mark.parametrize("operation", ["free_bytes", "reclaim_cache"])
def test_admission_device_failure_requires_restart(
    worker_config: WorkerConfig, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """Handle a post-load device telemetry fault without charging the release.

    Parameters
    ----------
    worker_config
        Configuration for the fake device and model releases.
    monkeypatch
        Inject an exception at the selected runtime operation.
    operation
        Device memory operation that fails after loading a model.
    """
    backend = FakeBackend()
    normal_load = backend.load

    def load_then_fail(artifact: ModelArtifact) -> FakeModel:
        """Fail memory admission after constructing the real fake model handle.

        Parameters
        ----------
        artifact
            Configured model release.

        Returns
        -------
        FakeModel
            Loaded handle that must be released after failed admission.
        """
        model = normal_load(artifact)
        if operation == "reclaim_cache":
            monkeypatch.setattr(backend, "free_bytes", Mock(return_value=0))
        monkeypatch.setattr(
            backend, operation, Mock(side_effect=RuntimeError("device error"))
        )
        return model

    monkeypatch.setattr(backend, "load", load_then_fail)
    worker = DeviceWorker(worker_config, lambda: backend)
    try:
        worker.set_residency("a", "1", "on_demand")
        with pytest.raises(
            WorkerError, match="Worker runtime needs restarting"
        ) as error:
            worker.predict("a", "1", b"image", float("inf"))
        assert error.value.status == 503
        assert worker.state()["healthy"] is False
        assert worker.models["a"].failures == 0
        assert backend.used == 0
    finally:
        worker.close()


def test_model_failure_is_isolated(worker_config: WorkerConfig) -> None:
    """Quarantine a failed release and continue serving the other model."""
    worker_config.max_reloads = 0
    backend = FakeBackend()
    with TestClient(create_worker_app(worker_config, lambda: backend)) as client:
        a = "/internal/models/a/versions/1"
        b = "/internal/models/b/versions/1"
        assert client.put(f"{a}/residency", json={"residency": "resident"}).is_success
        assert client.put(f"{b}/residency", json={"residency": "on_demand"}).is_success
        assert client.post(f"{a}/infer", content=b"fail").status_code == 503
        assert client.post(f"{a}/infer", content=b"another request").status_code == 503
        assert client.post(f"{b}/infer", content=b"normal").content == b"normal"
        assert client.get("/healthz").is_success


def test_pending_inference_blocks_unload(worker_config: WorkerConfig) -> None:
    """Protect models that have already accepted an inference request."""
    worker = DeviceWorker(worker_config, FakeBackend)
    try:
        worker.set_residency("a", "1", "resident")
        worker.admit("a")
        with pytest.raises(WorkerError, match="pending"):
            worker.set_residency("a", "1", "disabled")
        worker.finish("a")
        worker.set_residency("a", "1", "disabled")
        assert worker.state()["free_bytes"] == 100
    finally:
        worker.close()


def test_startup_and_worker_deadline(worker_config: WorkerConfig) -> None:
    """Warm the manifest's resident model and enforce a short inference deadline."""
    worker_config.models["a"].residency = "resident"
    with TestClient(create_worker_app(worker_config, FakeBackend)) as client:
        response = client.post(
            "/internal/models/a/versions/1/infer",
            content=b"slow",
            headers={"X-Inference-Timeout-Ms": "15"},
        )
    assert response.status_code == 504


@pytest.mark.parametrize(
    ("supplied", "payload", "status"),
    [("trace-42", b"private-image-data", 200), ("invalid id", b"fail", 503)],
)
def test_inference_logs_across_services(
    gateway_config: GatewayConfig,
    worker_config: WorkerConfig,
    caplog: pytest.LogCaptureFixture,
    request: pytest.FixtureRequest,
    supplied: str,
    payload: bytes,
    status: int,
) -> None:
    """Follow one image through both HTTP applications using their shared ID.

    Parameters
    ----------
    gateway_config
        Gateway routing helmet version 3 to the OM worker.
    worker_config
        Manifest for the simulated device.
    caplog
        Captured application log records.
    request
        Removes the test's Loguru sink after each case.
    supplied
        Caller ID to preserve or replace.
    payload
        Image bytes that produce a normal result or a simulated device fault.
    status
        Expected HTTP status from both services.
    """
    artifact = worker_config.models.pop("a")
    artifact.version = "3"
    artifact.residency = "resident"
    worker_config.models["helmet"] = artifact
    sink = logger.add(caplog.handler, level="INFO", format="{message}", diagnose=False)
    request.addfinalizer(partial(logger.remove, sink))
    with TestClient(create_worker_app(worker_config, FakeBackend)) as worker:

        def forward(request: httpx.Request) -> httpx.Response:
            """Relay the gateway request to the device's in-process HTTP client.

            Parameters
            ----------
            request
                Outbound gateway request including correlation headers.

            Returns
            -------
            httpx.Response
                Worker response as received by the gateway.
            """
            result = worker.post(
                request.url.path, content=request.content, headers=request.headers
            )
            return httpx.Response(
                result.status_code, content=result.content, headers=result.headers
            )

        with TestClient(
            create_app(gateway_config, transport=httpx.MockTransport(forward))
        ) as gateway:
            response = gateway.post(
                "/v1/vision/helmet/infer",
                content=payload,
                headers={"Content-Type": "image/jpeg", "X-Request-ID": supplied},
            )
    assert response.status_code == status
    request_id = response.headers["X-Request-ID"]
    if supplied == "trace-42":
        assert request_id == supplied
    else:
        assert len(bytes.fromhex(request_id)) == 16
    assert caplog.text.count(f"Inference request_id={request_id} ") == 2
    assert f"worker=om status={status}" in caplog.text
    if status == 503:
        assert f"Inference failed for helmet@3 request_id={request_id}" in caplog.text
    assert "private-image-data" not in caplog.text


@pytest.mark.parametrize("budget", ["gateway", "model", "worker"])
def test_incomplete_upload_expires_within_request_budget(
    gateway_config: GatewayConfig, worker_config: WorkerConfig, budget: str
) -> None:
    """Send an incomplete request directly to the application and expect a 504.

    Parameters
    ----------
    gateway_config
        Static gateway configuration with one published image model.
    worker_config
        Configuration for the fake device worker.
    budget
        Deadline source to exercise before inference admission.
    """
    headers = {"Content-Type": "image/png", "X-Inference-Timeout-Ms": "25"}
    if budget == "worker":
        app = create_worker_app(worker_config, FakeBackend)
        path = "/internal/models/a/versions/1/infer"
    else:
        gateway_config.service.request_timeout_seconds = (
            0.025 if budget == "gateway" else 5
        )
        if budget == "model":
            gateway_config.models["helmet"].profile = ModelProfile(
                runtime="om",
                resident_bytes=1,
                load_bytes=1,
                service_seconds=0.01,
                deadline_seconds=0.025,
            )
        app = create_app(gateway_config)
        path = "/v1/vision/helmet/infer"

    async def partial_upload() -> AsyncIterator[bytes]:
        """Start sending bytes and wait indefinitely before finishing the body."""
        yield b"partial image"
        await asyncio.Event().wait()

    async def scenario() -> None:
        """Send the streaming request within the application's real lifespan."""
        observer = Mock()
        async with app.router.lifespan_context(app) as state:

            async def with_state(scope: Scope, receive: Receive, send: Send) -> None:
                """Pass lifespan state to the HTTP request as the server would."""
                scope["state"] = dict(state or {})
                if budget == "model":
                    scope["state"]["controller"] = observer
                await app(scope, receive, send)

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=with_state), base_url="http://test"
            ) as client:
                response = await asyncio.wait_for(
                    client.post(path, headers=headers, content=partial_upload()),
                    timeout=1,
                )
                assert response.status_code == 504
                if budget == "model":
                    observer.observe.assert_called_once()
                    assert observer.observe.call_args.args[2:] == (False, 0)

    asyncio.run(scenario())


def test_snapshot_memory_failure_has_no_model_attribution(
    worker_config: WorkerConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep a device-wide snapshot failure out of model recovery counters.

    Parameters
    ----------
    worker_config
        Configuration used to warm and run a model before the failure.
    monkeypatch
        Instrumentation for the fake model and device memory query.
    """
    worker_config.models["a"].residency = "resident"
    backend = FakeBackend()
    predict = FakeModel.predict
    progress: list[tuple[str | None, bool]] = []

    def predict_then_fail_query(model: FakeModel, image: bytes) -> Prediction:
        """Make the next device snapshot fail after successful inference.

        Parameters
        ----------
        model
            Fake loaded model.
        image
            Warmup or inference payload.

        Returns
        -------
        Prediction
            Native result from the fake model.
        """
        result = predict(model, image)
        if image == b"request":
            monkeypatch.setattr(
                backend,
                "free_bytes",
                Mock(side_effect=RuntimeError("cannot read device memory")),
            )
        return result

    monkeypatch.setattr(FakeModel, "predict", predict_then_fail_query)
    with TestClient(
        create_worker_app(
            worker_config,
            lambda: backend,
            lambda model, fatal: progress.append((model, fatal)),
        )
    ) as client:
        response = client.post(
            "/internal/models/a/versions/1/infer", content=b"request"
        )
        assert response.content == b"request"
        assert client.get("/healthz").status_code == 503
    assert progress[-2:] == [("", False), (None, True)]


def test_rejects_residency_without_workspace(worker_config: WorkerConfig) -> None:
    """Reject a model before publishing readiness if its workspace cannot fit."""
    worker_config.models["a"].workspace_bytes = 45
    backend = FakeBackend()
    with TestClient(create_worker_app(worker_config, lambda: backend)) as client:
        response = client.put(
            "/internal/models/a/versions/1/residency", json={"residency": "resident"}
        )
        assert response.status_code == 503
        assert (
            client.get("/internal/state").json()["models"][0]["availability"]
            == "unavailable"
        )
    assert backend.loads == []
