"""Produce an initial placement candidate for operator approval."""

import argparse
from pathlib import Path

import yaml

from inference_server.api.config import load_manifest
from inference_server.placement.planner import initial_plan


def main() -> None:
    """Write a new candidate placement from measured model profiles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        service, models = load_manifest(args.config)
        plan = initial_plan(models, service.worker_inventory)
        contents = {
            name: assignment.model_dump(mode="json", exclude_defaults=True)
            for name, assignment in plan.items()
        }
        with args.output.open("x", encoding="utf-8") as output:
            yaml.safe_dump(contents, output, sort_keys=True)
    except (ValueError, OSError) as error:
        parser.error(str(error))
