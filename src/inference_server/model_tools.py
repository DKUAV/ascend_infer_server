"""Export static graphs, compile OM artifacts, and measure a dedicated worker."""

import argparse
import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from typing import Any

import httpx
import yaml

from inference_server.placement.controller import WorkerState


def export_onnx(
    factory: str, checkpoint: Path, output: Path, shape: Sequence[int], input_name: str
) -> None:
    """Export a CPU model built by the algorithm team's checkpoint factory."""
    module, separator, name = factory.partition(":")
    if not separator or not module or not name:
        raise ValueError("The export factory must be module:callable")
    if output.suffix != ".onnx":
        raise ValueError("The export path must end in .onnx")
    if output.exists():
        raise FileExistsError(output)
    torch: Any = import_module("torch")
    build = getattr(import_module(module), name)
    model = build(checkpoint).cpu().eval()
    sample = torch.zeros(tuple(shape), dtype=torch.float32)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        torch.onnx.export(
            model,
            sample,
            str(staged),
            opset_version=17,
            input_names=[input_name],
            dynamo=False,
            external_data=False,
        )
        output.hardlink_to(staged)


def compile_om(
    onnx: Path, output: Path, shape: Sequence[int], input_name: str, soc: str
) -> None:
    """Run the installed ATC offline compiler for one static NCHW input."""
    if output.suffix != ".om":
        raise ValueError("The ATC output path must end in .om")
    if output.exists():
        raise FileExistsError(output)
    dimensions = ",".join(str(dimension) for dimension in shape)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        subprocess.run(
            [
                "atc",
                f"--model={onnx}",
                "--framework=5",
                f"--output={staged.with_suffix('')}",
                f"--soc_version={soc}",
                "--input_format=NCHW",
                f"--input_shape={input_name}:{dimensions}",
            ],
            check=True,
        )
        output.hardlink_to(staged)


def profile_worker(
    client: httpx.Client,
    endpoint: str,
    model_id: str,
    version: str,
    image: bytes,
    repetitions: int,
    sample_free_bytes: Callable[[], int],
) -> dict[str, str | int | float]:
    """Profile one release on a dedicated worker and restore it to disabled."""
    endpoint = endpoint.rstrip("/")
    url = f"{endpoint}/internal/models/{model_id}/versions/{version}"
    state = _state(client, endpoint)
    if not state.healthy or any(
        model.residency != "disabled" for model in state.models
    ):
        raise ValueError(
            "Profiling requires a healthy dedicated worker with disabled models"
        )
    model = next(
        (
            item
            for item in state.models
            if (item.model_id, item.version) == (model_id, version)
        ),
        None,
    )
    if model is None:
        raise ValueError("The exact model release must be listed on the worker")
    if repetitions <= 0 or not image:
        raise ValueError("A warmup image and positive repetition count are required")

    def warm() -> None:
        """Load and warm the requested release through the worker API."""
        client.put(
            f"{url}/residency", json={"residency": "resident"}
        ).raise_for_status()

    def infer() -> None:
        """Execute the sample workload while device memory is being sampled."""
        for _ in range(repetitions):
            client.post(
                f"{url}/infer",
                content=image,
                headers={"X-Inference-Timeout-Ms": "120000"},
            ).raise_for_status()

    before = sample_free_bytes()
    try:
        load_free = _sample_during(warm, sample_free_bytes)
        after = sample_free_bytes()
        infer_free = _sample_during(infer, sample_free_bytes)
        final = _state(client, endpoint)
        measured = next(
            (
                item
                for item in final.models
                if (item.model_id, item.version) == (model_id, version)
            ),
            None,
        )
    except (Exception, KeyboardInterrupt) as error:
        try:
            _disable(client, url)
        except (httpx.HTTPError, ValueError) as cleanup_error:
            error.add_note(f"Worker cleanup also failed: {cleanup_error}")
        raise
    else:
        _disable(client, url)
    resident = before - after
    if measured is None or not final.healthy or measured.availability != "ready":
        raise ValueError("The profiled release did not remain ready")
    executions = measured.completed - model.completed
    duration = measured.execution_seconds - model.execution_seconds
    if resident <= 0 or executions != repetitions or duration <= 0:
        raise ValueError(
            "The memory samples or execution counters do not qualify this profile"
        )
    return {
        "runtime": state.runtime,
        "resident_bytes": resident,
        "load_bytes": max(resident, before - load_free),
        "workspace_bytes": max(0, after - infer_free),
        "service_seconds": duration / executions,
    }


def _disable(client: httpx.Client, url: str) -> None:
    """Wait for a timed-out inference to release the worker before unloading."""
    deadline = monotonic() + 30
    while True:
        response = client.put(
            f"{url}/residency", json={"residency": "disabled"}, timeout=5
        )
        if response.status_code != 503 or monotonic() >= deadline:
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict) or result.get("residency") != "disabled":
                raise ValueError("The worker did not confirm unload")
            return
        sleep(0.2)


def _state(client: httpx.Client, endpoint: str) -> WorkerState:
    """Read device state without going through the public gateway."""
    response = client.get(f"{endpoint}/internal/state")
    response.raise_for_status()
    return WorkerState.model_validate_json(response.content)


def _sample_during(
    operation: Callable[[], None], read_free_bytes: Callable[[], int]
) -> int:
    """Sample device memory around a blocking operation using an independent reader."""
    stop = Event()
    started = Event()

    def observe() -> int:
        """Collect the smallest available-memory sample."""
        try:
            minimum = read_free_bytes()
        finally:
            started.set()
        while not stop.wait(0.02):
            minimum = min(minimum, read_free_bytes())
        return minimum

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(observe)
        try:
            started.wait()
            if future.done():
                future.result()
            operation()
        finally:
            stop.set()
        return min(future.result(), read_free_bytes())


def main() -> None:
    """Run a conversion or profiling task in its intended host environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="operation", required=True)
    export = subcommands.add_parser("export-onnx")
    export.add_argument("--factory", required=True)
    export.add_argument("--checkpoint", type=Path, required=True)
    compile_parser = subcommands.add_parser("compile-om")
    compile_parser.add_argument("--onnx", type=Path, required=True)
    compile_parser.add_argument("--soc", default="Ascend910B2")
    for command in (export, compile_parser):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--shape", type=int, nargs="+", required=True)
        command.add_argument("--input-name", default="images")
    profile = subcommands.add_parser("profile")
    profile.add_argument("--worker", required=True)
    profile.add_argument("--model", required=True)
    profile.add_argument("--version", required=True)
    profile.add_argument("--sample", type=Path, required=True)
    profile.add_argument("--output", type=Path, required=True)
    profile.add_argument("--repetitions", type=int, default=20)
    profile.add_argument(
        "--memory-command",
        nargs=argparse.REMAINDER,
        required=True,
        help="Last argument. Command that prints available device memory in bytes.",
    )
    args = parser.parse_args()
    try:
        if args.operation == "profile":
            if not args.memory_command or args.output.exists():
                raise ValueError("Supply a memory command and an unused output path")

            def read_available() -> int:
                """Read device memory from the host's selected telemetry command."""
                result = subprocess.run(
                    args.memory_command,
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                available = int(result.stdout.strip())
                if available < 0:
                    raise ValueError("Available memory must be nonnegative bytes")
                return available

            with httpx.Client(timeout=120, trust_env=False) as client:
                metrics = profile_worker(
                    client,
                    args.worker,
                    args.model,
                    args.version,
                    args.sample.read_bytes(),
                    args.repetitions,
                    read_available,
                )
            with args.output.open("x", encoding="utf-8") as output:
                yaml.safe_dump(metrics, output, sort_keys=False)
            return
        if len(args.shape) != 4 or min(args.shape) <= 0:
            raise ValueError("Provide four positive static NCHW dimensions")
        if args.operation == "export-onnx":
            export_onnx(
                args.factory, args.checkpoint, args.output, args.shape, args.input_name
            )
        else:
            compile_om(args.onnx, args.output, args.shape, args.input_name, args.soc)
    except (ValueError, OSError, subprocess.SubprocessError, httpx.HTTPError) as error:
        parser.error("\n".join((str(error), *getattr(error, "__notes__", ()))))
