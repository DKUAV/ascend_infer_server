"""Run an OM or TorchNPU worker from a versioned model manifest."""

import argparse
from os import getenv
from pathlib import Path

import yaml

from inference_server.logger import configure_logging
from inference_server.worker.contracts import WorkerConfig
from inference_server.worker.supervisor import supervise


def main() -> None:
    """Read a worker manifest and run one device-owning HTTP process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    configure_logging("supervisor")
    try:
        config = WorkerConfig.model_validate(
            yaml.safe_load(args.config.read_text(encoding="utf-8"))
        )
        config.image_release = (
            getenv("INFERENCE_WORKER_IMAGE_RELEASE") or config.image_release
        )
        for artifact in config.models.values():
            artifact.artifact = args.config.parent / artifact.artifact
            artifact.sample = args.config.parent / artifact.sample
        if config.fault_file is not None:
            config.fault_file = args.config.parent / config.fault_file
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))

    raise SystemExit(supervise(config, args.host, args.port))
