"""Verify startup validation against incompatible placement data."""

from pathlib import Path

import pytest

from inference_server.api.config import load_config


def test_config_paths_are_relative_to_service(config_path: Path) -> None:
    """Load default relative config paths from a different directory.

    Parameters
    ----------
    config_path
        Service configuration outside the process working directory.
    """
    config = load_config(config_path)
    assert config.models["helmet"].version == "3"
    assert config.placement["mask"].residency == "on_demand"
    assert str(config.service.workers["torch"]) == "http://torch-worker:8002/"


@pytest.mark.parametrize(
    ("placement", "error_message"),
    [
        ('helmet: {version: "3", worker: om}\n', "every configured model"),
        (
            'helmet: {version: "1", worker: om}\nmask: {version: "2", worker: torch}\n',
            "active model version",
        ),
        (
            'helmet: {version: "3", worker: unknown}\nmask: {version: "2", worker: torch}\n',
            "unknown worker",
        ),
        ("[unclosed", "Cannot read"),
    ],
)
def test_invalid_placement(
    config_path: Path, placement: str, error_message: str
) -> None:
    """Reject invalid placements before starting the application.

    Parameters
    ----------
    config_path
        Service configuration file.
    placement
        Invalid placement YAML to validate.
    error_message
        Expected diagnostic message fragment.
    """
    config_path.with_name("placement.yaml").write_text(placement, encoding="utf-8")
    with pytest.raises(ValueError, match=error_message):
        load_config(config_path)


@pytest.mark.parametrize("setting", ["startup_plan: best", "auto_schedule: true"])
def test_rejects_unsupported_startup_modes(config_path: Path, setting: str) -> None:
    """Tell operators when a requested startup mode is unavailable.

    Parameters
    ----------
    config_path
        Service configuration file.
    setting
        Startup mode unsupported by the current implementation.
    """
    with config_path.open("a", encoding="utf-8") as file:
        file.write(f"{setting}\n")
    with pytest.raises(ValueError, match="Invalid configuration"):
        load_config(config_path)
