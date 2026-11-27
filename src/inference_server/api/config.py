"""Load the model catalog, worker addresses, and initial placement."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, ValidationError

type ModelId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")]
type ModelVersion = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")]


class ServiceConfig(BaseModel):
    """Configure the worker endpoints and the startup files for the gateway."""

    model_config = ConfigDict(extra="forbid")

    workers: dict[str, AnyHttpUrl]
    models: Path = Path("models.yaml")
    initial_plan: Path = Path("placement.yaml")
    startup_plan: Literal["initial"] = "initial"
    auto_schedule: Literal[False] = False
    request_timeout_seconds: float = Field(default=5, gt=0, allow_inf_nan=False)


class ModelRelease(BaseModel):
    """Identify the active release and task shown in the public catalog."""

    model_config = ConfigDict(extra="forbid")

    version: ModelVersion
    task: Annotated[str, Field(min_length=1)]


class Placement(BaseModel):
    """Assign a configured model release to a single worker."""

    model_config = ConfigDict(extra="forbid")

    version: ModelVersion
    worker: str
    residency: Literal["resident", "on_demand"] = "resident"


class GatewayConfig(BaseModel):
    """Hold the configuration validated before the gateway starts."""

    service: ServiceConfig
    models: dict[ModelId, ModelRelease]
    placement: dict[ModelId, Placement]


def load_config(path: Path) -> GatewayConfig:
    """Read and validate the YAML configuration for the gateway.

    Parameters
    ----------
    path
        Service configuration path. The other files resolve relative to it.

    Returns
    -------
    GatewayConfig
        Model catalog, worker addresses, and initial placement.

    Raises
    ------
    ValueError
        A file is unreadable or invalid, or a model has an invalid placement.
    """
    try:
        service = ServiceConfig.model_validate(_read_yaml(path))
    except ValidationError as error:
        raise ValueError(f"Invalid configuration in {path}: {error}") from error
    for worker, endpoint in service.workers.items():
        if endpoint.query is not None or endpoint.fragment is not None:
            raise ValueError(
                f"Worker {worker!r} must use a base URL without a query or fragment"
            )
    models_path = path.parent / service.models
    placement_path = path.parent / service.initial_plan

    config = GatewayConfig.model_validate(
        {
            "service": service,
            "models": _read_yaml(models_path),
            "placement": _read_yaml(placement_path),
        }
    )
    if config.models.keys() != config.placement.keys():
        raise ValueError(
            "Initial placement must assign every configured model exactly once"
        )
    for model_id, assignment in config.placement.items():
        if config.models[model_id].version != assignment.version:
            raise ValueError(
                f"Placement for {model_id!r} must use its active model version"
            )
        if assignment.worker not in service.workers:
            raise ValueError(
                f"Placement for {model_id!r} uses unknown worker {assignment.worker!r}"
            )
    return config


def _read_yaml(path: Path) -> object:
    """Read a UTF-8 YAML file.

    Parameters
    ----------
    path
        File to read.

    Returns
    -------
    object
        Parsed YAML document.

    Raises
    ------
    ValueError
        The file cannot be read or parsed.
    """
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"Cannot read {path}: {error}") from error
