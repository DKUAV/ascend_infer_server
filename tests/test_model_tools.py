"""Verify offline artifact commands and isolated worker measurement."""

import json
import subprocess
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from inference_server import model_tools
from inference_server.model_tools import compile_om, export_onnx, profile_worker


def test_atc_receives_target_shape_and_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass explicit static input metadata to ATC and require its artifact."""
    output = tmp_path / "network.om"

    def fake_run(
        command: list[str], *, check: bool
    ) -> subprocess.CompletedProcess[str]:
        """Simulate an ATC run after validating its arguments."""
        assert check
        assert command[0] == "atc"
        assert "--soc_version=Ascend910B2" in command
        assert "--input_shape=images:1,3,640,640" in command
        staged = Path(
            next(part[9:] for part in command if part.startswith("--output="))
        ).with_suffix(".om")
        assert staged != output
        staged.write_bytes(b"om")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    compile_om(
        tmp_path / "network.onnx", output, (1, 3, 640, 640), "images", "Ascend910B2"
    )
    assert output.read_bytes() == b"om"
    with pytest.raises(FileExistsError):
        compile_om(
            tmp_path / "network.onnx", output, (1, 3, 640, 640), "images", "Ascend910B2"
        )


def test_failed_atc_leaves_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep a failed compiler's partial file out of the release directory."""
    output = tmp_path / "network.om"

    def fail(command: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        """Create a partial file before simulating a compiler error."""
        assert check
        staged = Path(
            next(part[9:] for part in command if part.startswith("--output="))
        ).with_suffix(".om")
        staged.write_bytes(b"partial")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        compile_om(
            tmp_path / "network.onnx", output, (1, 3, 640, 640), "images", "Ascend910B2"
        )
    assert not output.exists()


def test_export_uses_factory_and_preserves_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Export the network to a staged path and refuse output collisions."""
    model = SimpleNamespace()
    model.cpu = model.eval = lambda: model
    output = tmp_path / "network.onnx"

    def fake_export(
        _model: object, sample: tuple[int, ...], path: str, **options: object
    ) -> None:
        """Verify the sample shape and produce one self-contained graph."""
        assert sample == (1, 3, 640, 640)
        assert options["external_data"] is False
        assert Path(path) != output
        Path(path).write_bytes(b"onnx")

    torch = SimpleNamespace(
        float32="float32",
        zeros=lambda shape, **_options: shape,
        onnx=SimpleNamespace(export=fake_export),
    )
    monkeypatch.setattr(
        model_tools,
        "import_module",
        lambda name: (
            torch if name == "torch" else SimpleNamespace(build=lambda _path: model)
        ),
    )
    export_onnx(
        "model:build", tmp_path / "network.pt", output, (1, 3, 640, 640), "images"
    )
    assert output.read_bytes() == b"onnx"
    with pytest.raises(FileExistsError):
        export_onnx(
            "model:build", tmp_path / "network.pt", output, (1, 3, 640, 640), "images"
        )


@pytest.mark.parametrize(
    "scenario", ["normal", "inference_error", "invalid_telemetry", "interrupted"]
)
def test_profile_restores_worker(scenario: str) -> None:
    """Return resource metrics and disable the release after success or failure."""
    policy = "disabled"
    completed = 0
    disable_attempts = 0

    def worker(request: httpx.Request) -> httpx.Response:
        """Return deterministic state and emulate inference memory use."""
        nonlocal policy, completed, disable_attempts
        if request.method == "PUT":
            desired = json.loads(request.content)["residency"]
            if desired == "disabled":
                disable_attempts += 1
                if disable_attempts == 1:
                    return httpx.Response(503)
            policy = desired
            return httpx.Response(200, json={"residency": policy})
        if request.method == "POST":
            if scenario == "inference_error":
                return httpx.Response(500)
            if scenario == "interrupted":
                raise KeyboardInterrupt
            completed += 1
            return httpx.Response(200)
        return httpx.Response(
            200,
            json={
                "runtime": "om",
                "healthy": True,
                "free_bytes": 100,
                "models": [
                    {
                        "model_id": "a",
                        "version": "1",
                        "residency": policy,
                        "availability": "ready"
                        if policy == "resident"
                        else "unavailable",
                        "completed": completed,
                        "execution_seconds": completed * 0.05,
                    }
                ],
            },
        )

    def free() -> int:
        """Return the available memory for the simulated device."""
        return 60 if policy == "resident" and scenario != "invalid_telemetry" else 100

    with httpx.Client(transport=httpx.MockTransport(worker)) as client:
        if scenario == "inference_error":
            with pytest.raises(httpx.HTTPStatusError):
                profile_worker(client, "http://worker", "a", "1", b"image", 3, free)
        elif scenario == "invalid_telemetry":
            with pytest.raises(ValueError, match="do not qualify"):
                profile_worker(client, "http://worker", "a", "1", b"image", 3, free)
        elif scenario == "interrupted":
            with pytest.raises(KeyboardInterrupt):
                profile_worker(client, "http://worker", "a", "1", b"image", 3, free)
        else:
            metrics = profile_worker(
                client, "http://worker", "a", "1", b"image", 3, free
            )
            assert metrics == {
                "runtime": "om",
                "resident_bytes": 40,
                "load_bytes": 40,
                "workspace_bytes": 0,
                "service_seconds": pytest.approx(0.05),
            }
    assert policy == "disabled"
    assert disable_attempts == 2


def test_interrupted_first_sample_stops_sampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Signal the sampler to stop even if interrupted before the first sample.

    Parameters
    ----------
    monkeypatch
        Interrupt the wait for the sampler's initial observation.
    """
    stop, started = Event(), Event()
    monkeypatch.setattr(started, "wait", Mock(side_effect=KeyboardInterrupt))
    monkeypatch.setattr(model_tools, "Event", Mock(side_effect=[stop, started]))
    operation = Mock()
    # The exhausted sampler terminates the test even if the stop event was missed.
    with pytest.raises(KeyboardInterrupt):
        model_tools._sample_during(operation, iter([100]).__next__)
    assert stop.is_set()
    operation.assert_not_called()
