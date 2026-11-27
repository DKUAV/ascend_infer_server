"""Fixtures for the gateway's configuration and model placement."""

from pathlib import Path

import pytest

from inference_server.api.config import GatewayConfig, load_config


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    """Create a configuration with two workers and two model releases.

    Parameters
    ----------
    tmp_path
        Temporary deployment directory supplied by pytest.

    Returns
    -------
    Path
        Service configuration file.
    """
    service = tmp_path / "service.yaml"
    service.write_text(
        "workers:\n  om: http://om-worker:8001\n  torch: http://torch-worker:8002\n",
        encoding="utf-8",
    )
    (tmp_path / "models.yaml").write_text(
        'helmet:\n  version: "3"\n  task: detection\nmask:\n  version: "2"\n  task: segmentation\n',
        encoding="utf-8",
    )
    (tmp_path / "placement.yaml").write_text(
        'helmet:\n  version: "3"\n  worker: om\n'
        'mask:\n  version: "2"\n  worker: torch\n  residency: on_demand\n',
        encoding="utf-8",
    )
    return service


@pytest.fixture
def gateway_config(config_path: Path) -> GatewayConfig:
    """Read the configured worker endpoints and model versions.

    Parameters
    ----------
    config_path
        Service configuration file.

    Returns
    -------
    GatewayConfig
        Validated gateway configuration.
    """
    return load_config(config_path)
