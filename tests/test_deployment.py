"""Verify that deployment manifests and mixed model discovery agree."""

import sys
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from inference_server.api import cli
from inference_server.api.app import create_app
from inference_server.api.config import GatewayConfig, VlmConfig, load_config


def test_repository_deployment_config_loads() -> None:
    """Load the committed starter manifests without hardware."""
    config = load_config(Path("deploy/config/service.yaml"))
    assert len(config.service.worker_inventory) == 7
    assert config.service.vlm is not None
    assert config.service.vlm.model_id == "qwen-vl"


def test_gateway_uses_compose_image_as_inventory_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read the deployment image reference in the Gateway's normal launch path.

    Parameters
    ----------
    monkeypatch
        Supply the Compose environment and capture the launch configuration.
    """
    manifest = Path("deploy/config/service.yaml")
    config = load_config(manifest)
    image = "registry.example/worker:v2"
    config.service.worker_inventory[
        "torch-5"
    ].image_release = "registry.example/torch:v1"
    make_app = Mock()
    monkeypatch.setattr(cli, "configure_logging", Mock())
    monkeypatch.setenv("INFERENCE_WORKER_IMAGE_RELEASE", image)
    monkeypatch.setattr(sys, "argv", ["inference-server", "--config", str(manifest)])
    monkeypatch.setattr(cli, "load_config", Mock(return_value=config))
    monkeypatch.setattr(cli, "create_app", make_app)
    monkeypatch.setattr(cli.uvicorn, "run", Mock())

    cli.main()

    make_app.assert_called_once_with(config)
    assert config.service.worker_inventory["om-1"].image_release == image
    assert (
        config.service.worker_inventory["torch-5"].image_release
        == "registry.example/torch:v1"
    )


def test_managed_gateway_warms_worker_before_serving(tmp_path: Path) -> None:
    """Exercise startup controls, readiness, and raw forwarding together."""
    config = GatewayConfig.model_validate(
        {
            "service": {
                "workers": {"om": "http://worker:8001"},
                "worker_inventory": {"om": {"runtime": "om", "memory_bytes": 100}},
                "state_db": tmp_path / "placement.sqlite3",
            },
            "models": {
                "a": {
                    "version": "1",
                    "task": "detection",
                    "profile": {
                        "runtime": "om",
                        "resident_bytes": 40,
                        "load_bytes": 60,
                        "service_seconds": 0.1,
                    },
                }
            },
            "placement": {"a": {"version": "1", "worker": "om"}},
        }
    )
    warm = False

    def upstream(request: httpx.Request) -> httpx.Response:
        """Emulate worker state before control and the result after warmup."""
        nonlocal warm
        if request.method == "PUT":
            assert request.url.path.endswith("/residency")
            warm = True
            return httpx.Response(200)
        if request.method == "POST":
            assert warm
            return httpx.Response(
                200,
                content=request.content,
                headers={"Content-Type": "application/octet-stream"},
            )
        return httpx.Response(
            200,
            json={
                "runtime": "om",
                "healthy": True,
                "free_bytes": 60,
                "models": [
                    {
                        "model_id": "a",
                        "version": "1",
                        "residency": "resident" if warm else "disabled",
                        "availability": "ready" if warm else "unavailable",
                    }
                ],
            },
        )

    with TestClient(create_app(config, transport=httpx.MockTransport(upstream))) as app:
        assert app.get("/v1/models").json()["data"][0]["availability"] == "ready"
        response = app.post(
            "/v1/vision/a/infer",
            content=b"image",
            headers={"Content-Type": "image/png"},
        )
        assert response.content == b"image"
        assert response.headers["content-type"] == "application/octet-stream"


@pytest.mark.parametrize(
    ("reported", "expected"), [("qwen-vl", "ready"), ("another-model", "unavailable")]
)
def test_catalog_includes_vlm(
    gateway_config: GatewayConfig, reported: str, expected: str
) -> None:
    """Merge VLM availability while preserving the vision catalog."""
    gateway_config.service.vlm = VlmConfig.model_validate(
        {
            "url": "http://vlm:8000",
            "model_id": "qwen-vl",
            "version": "1",
        }
    )

    def upstream(request: httpx.Request) -> httpx.Response:
        """Simulate a VLM model list and ordinary worker state."""
        if request.url.host == "vlm":
            assert request.url.path == "/v1/models"
            return httpx.Response(200, json={"data": [{"id": reported}]})
        return httpx.Response(200, json={"models": []})

    client = TestClient(
        create_app(gateway_config, transport=httpx.MockTransport(upstream))
    )
    with client:
        catalog = client.get("/v1/models").json()["data"]
    assert len(catalog) == 3
    assert catalog[-1] == {
        "id": "qwen-vl",
        "version": "1",
        "task": "vision_language",
        "availability": expected,
    }
