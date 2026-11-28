"""Load the model catalog, worker addresses, and initial placement."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    model_validator,
)

type ModelId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")]
type ModelVersion = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")]
type Runtime = Literal["om", "torch"]


class WorkerCapacity(BaseModel):
    """Describe the runtime and measured usable memory of one card."""

    runtime: Runtime
    memory_bytes: int = Field(gt=0)
    headroom_bytes: int = Field(default=0, ge=0)
    image_release: str | None = Field(default=None, pattern=r"^\S+$")


class VlmConfig(BaseModel):
    """Declare the independently served VLM catalog entry."""

    model_config = ConfigDict(extra="forbid")

    url: AnyHttpUrl
    model_id: str = Field(min_length=1)
    version: ModelVersion


class ModelProfile(BaseModel):
    """Describe measured resource demands for one active release."""

    runtime: Runtime
    resident_bytes: int = Field(gt=0)
    load_bytes: int = Field(gt=0)
    workspace_bytes: int = Field(default=0, ge=0)
    service_seconds: float = Field(gt=0, allow_inf_nan=False)
    estimated_rps: float = Field(default=1, ge=0, allow_inf_nan=False)
    deadline_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    compatible_workers: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_peak(self) -> "ModelProfile":
        """Require the measured load peak to cover the resident footprint."""
        if self.load_bytes < self.resident_bytes:
            raise ValueError("load_bytes must cover resident_bytes")
        return self


class ServiceConfig(BaseModel):
    """Configure the worker endpoints and the startup files for the gateway."""

    model_config = ConfigDict(extra="forbid")

    workers: dict[str, AnyHttpUrl]
    worker_inventory: dict[str, WorkerCapacity] = Field(default_factory=dict)
    models: Path = Path("models.yaml")
    initial_plan: Path = Path("placement.yaml")
    startup_plan: Literal["initial", "best"] = "initial"
    auto_schedule: bool = False
    state_db: Path = Path("placement.sqlite3")
    observation_seconds: float = Field(default=60, gt=0, allow_inf_nan=False)
    control_timeout_seconds: float = Field(default=60, gt=0, allow_inf_nan=False)
    latency_target_seconds: float = Field(default=1, gt=0, allow_inf_nan=False)
    vlm: VlmConfig | None = None
    request_timeout_seconds: float = Field(default=5, gt=0, allow_inf_nan=False)


class ModelRelease(BaseModel):
    """Identify the active release and task shown in the public catalog."""

    model_config = ConfigDict(extra="forbid")

    version: ModelVersion
    task: Annotated[str, Field(min_length=1)]
    artifact_release: str | None = Field(default=None, pattern=r"^\S+$")
    profile: ModelProfile | None = None


class Placement(BaseModel):
    """Assign a configured model release to a single worker."""

    model_config = ConfigDict(extra="forbid")

    version: ModelVersion
    worker: str
    replicas: tuple[str, ...] = ()
    residency: Literal["resident", "on_demand"] = "resident"

    @property
    def workers(self) -> tuple[str, ...]:
        """Return the primary worker and replica workers in routing order."""
        return (self.worker, *self.replicas)


class GatewayConfig(BaseModel):
    """Hold the configuration validated before the gateway starts."""

    service: ServiceConfig
    models: dict[ModelId, ModelRelease]
    placement: dict[ModelId, Placement]

    def validate_placement(self, placement: dict[ModelId, Placement]) -> None:
        """Check model versions, compatibility, and references in a plan."""
        if self.models.keys() != placement.keys():
            raise ValueError(
                "Initial placement must assign every configured model exactly once"
            )
        for name, assignment in placement.items():
            release = self.models[name]
            if release.version != assignment.version:
                raise ValueError(
                    f"Placement for {name!r} must use its active model version"
                )
            if len(set(assignment.workers)) != len(assignment.workers):
                raise ValueError(f"Repeated worker in placement for {name!r}")
            if assignment.replicas and not self.service.worker_inventory:
                raise ValueError(f"Replicas for {name!r} require a worker inventory")
            for worker in assignment.workers:
                if worker not in self.service.workers:
                    raise ValueError(
                        f"Placement for {name!r} uses unknown worker {worker!r}"
                    )
                if (
                    self.service.worker_inventory
                    and worker not in self.service.worker_inventory
                ):
                    raise ValueError(
                        f"Placement for {name!r} uses unmanaged worker {worker!r}"
                    )
                profile = release.profile
                if profile is not None and worker in self.service.worker_inventory:
                    capacity = self.service.worker_inventory[worker]
                    if profile.runtime != capacity.runtime or (
                        profile.compatible_workers
                        and worker not in profile.compatible_workers
                    ):
                        raise ValueError(
                            f"Placement for {name!r} uses incompatible worker {worker!r}"
                        )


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
    service, models = load_manifest(path)
    placement_path = path.parent / service.initial_plan

    config = GatewayConfig.model_validate(
        {
            "service": service,
            "models": models,
            "placement": _read_yaml(placement_path),
        }
    )
    config.validate_placement(config.placement)
    return config


def load_manifest(path: Path) -> tuple[ServiceConfig, dict[ModelId, ModelRelease]]:
    """Load model and worker declarations without requiring a placement file."""
    try:
        service = ServiceConfig.model_validate(_read_yaml(path))
        models = TypeAdapter(dict[ModelId, ModelRelease]).validate_python(
            _read_yaml(path.parent / service.models)
        )
    except ValidationError as error:
        raise ValueError(f"Invalid configuration in {path}: {error}") from error
    for worker, endpoint in service.workers.items():
        if endpoint.query is not None or endpoint.fragment is not None:
            raise ValueError(
                f"Worker {worker!r} must use a base URL without a query or fragment"
            )
    if not service.worker_inventory.keys() <= service.workers.keys():
        raise ValueError("Worker inventory entries must have an HTTP address")
    if service.vlm is not None and service.vlm.model_id in models:
        raise ValueError("The VLM must have a distinct public model ID")
    if service.vlm is not None and (
        service.vlm.url.query is not None or service.vlm.url.fragment is not None
    ):
        raise ValueError("The VLM must use a base URL without a query or fragment")
    scheduling = bool(
        service.worker_inventory
        or service.auto_schedule
        or service.startup_plan == "best"
    )
    if scheduling and (
        not service.worker_inventory
        or any(model.profile is None for model in models.values())
    ):
        raise ValueError(
            "Invalid configuration: scheduling needs worker inventory and model profiles"
        )
    service.state_db = path.parent / service.state_db
    return service, models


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
