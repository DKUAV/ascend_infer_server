"""Supervise a device process independently of native execution stalls."""

import json
import multiprocessing
import signal
from hashlib import sha256
from os import getenv
from pathlib import Path
from time import monotonic
from types import FrameType
from typing import Any

import uvicorn
from pydantic import TypeAdapter

from inference_server.logger import configure_logging, logger
from inference_server.worker.app import create_worker_app
from inference_server.worker.contracts import WorkerConfig
from inference_server.worker.runtimes import AscendBackend, TorchBackend


def supervise(config: WorkerConfig, host: str, port: int) -> int:
    """Enforce device progress and retain repeated fault attribution across restarts."""
    faults = _read_faults(config.fault_file)
    versions = {
        name: sha256(f"{name}@{artifact.version}".encode()).hexdigest()
        for name, artifact in config.models.items()
    }
    eligible = {
        name: artifact
        for name, artifact in config.models.items()
        if faults.get(versions[name], 0) <= config.max_reloads
    }
    config = config.model_copy(update={"models": eligible})
    for name in versions.keys() - eligible.keys():
        logger.error("Suspended repeatedly failing model {}", name)

    context = multiprocessing.get_context("spawn")
    activity = context.Value("d", monotonic(), lock=False)
    model_tag = context.Array("c", 65, lock=False)
    child = context.Process(
        target=_serve, args=(config, host, port, activity, model_tag, versions)
    )
    child.start()
    logger.info(
        "Started worker pid={} runtime={} visible_devices={}",
        child.pid,
        config.runtime,
        getenv("ASCEND_VISIBLE_DEVICES", "unset"),
    )
    stopping = False
    fatal_tag: bytes | None = None

    def stop(_signum: int, _frame: FrameType | None) -> None:
        """Request termination in the supervision loop."""
        nonlocal stopping
        stopping = True

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        while child.is_alive() and not stopping:
            started = activity.value
            if started < 0 or (
                started and monotonic() - started > config.watchdog_seconds
            ):
                fatal_tag = model_tag.value
                logger.error("Device thread stopped making progress")
                break
            child.join(timeout=0.25)
    except KeyboardInterrupt:
        stopping = True
    finally:
        if child.is_alive():
            child.terminate()
            child.join(timeout=5)
            if child.is_alive():
                child.kill()
                child.join()
        signal.signal(signal.SIGTERM, previous)

    if stopping:
        logger.info("Stopped worker pid={}", child.pid)
        return 0
    tag = (fatal_tag if fatal_tag is not None else model_tag.value).decode("ascii")
    if tag in versions.values() and config.fault_file is not None:
        faults[tag] = faults.get(tag, 0) + 1
        scratch = config.fault_file.with_suffix(".tmp")
        scratch.write_text(json.dumps(faults), encoding="utf-8")
        scratch.replace(config.fault_file)
    logger.error("Worker exited pid={} exitcode={}", child.pid, child.exitcode)
    return child.exitcode or 1


def _serve(
    config: WorkerConfig,
    host: str,
    port: int,
    activity: Any,
    model_tag: Any,
    versions: dict[str, str],
) -> None:
    """Run the HTTP and device threads in a subprocess monitored by its parent."""

    def progress(model: str | None, fatal: bool) -> None:
        """Publish the currently executing release and its start time."""
        if activity.value < 0:
            return
        if fatal:
            activity.value = -1
        elif model is None:
            activity.value = 0
            model_tag.value = b""
        else:
            model_tag.value = versions.get(model, "").encode("ascii")
            activity.value = monotonic()

    configure_logging("worker")
    logger.info(
        "Starting device runtime={} device={:d} visible_devices={} models={:d} queue_size={:d}",
        config.runtime,
        config.device,
        getenv("ASCEND_VISIBLE_DEVICES", "unset"),
        len(config.models),
        config.queue_size,
    )
    backend = AscendBackend if config.runtime == "om" else TorchBackend
    uvicorn.run(
        create_worker_app(config, lambda: backend(config.device), progress),
        host=host,
        port=port,
    )


def _read_faults(path: Path | None) -> dict[str, int]:
    """Read the persisted crash counters for this worker."""
    if path is None:
        return {}
    try:
        return TypeAdapter(dict[str, int]).validate_json(path.read_bytes())
    except FileNotFoundError:
        return {}
