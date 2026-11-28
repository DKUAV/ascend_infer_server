"""Start the vision gateway from deployment configuration."""

import argparse
from os import getenv
from pathlib import Path

import uvicorn

from inference_server.api.app import create_app
from inference_server.api.config import load_config
from inference_server.logger import configure_logging, logger


def main() -> None:
    """Read command-line options, validate the configuration, and serve requests.

    Raises
    ------
    SystemExit
        The command-line arguments or deployment configuration are invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Service YAML path")
    parser.add_argument("--host", default="127.0.0.1", help="Listen address")
    parser.add_argument("--port", type=int, default=8000, help="Listen port")
    args = parser.parse_args()
    configure_logging("gateway")

    try:
        config = load_config(args.config)
    except ValueError as error:
        parser.error(str(error))

    image_release = getenv("INFERENCE_WORKER_IMAGE_RELEASE")
    if image_release:
        for capacity in config.service.worker_inventory.values():
            if capacity.image_release is None:
                capacity.image_release = image_release

    logger.info(
        "Starting gateway workers={:d} models={:d} startup_plan={} auto_schedule={}",
        len(config.service.workers),
        len(config.models),
        config.service.startup_plan,
        config.service.auto_schedule,
    )
    uvicorn.run(create_app(config), host=args.host, port=args.port)
