"""Contracts for versioned worker artifacts and device runtimes."""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

type Residency = Literal["resident", "on_demand", "disabled"]
type Runtime = Literal["om", "torch"]
type Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")]


class ModelArtifact(BaseModel):
    """Describe a model and its measured device memory requirements."""

    model_config = ConfigDict(extra="forbid")

    version: Identifier
    artifact: Path
    artifact_release: str | None = Field(default=None, pattern=r"^\S+$")
    sample: Path
    adapter: str
    load_bytes: int = Field(gt=0)
    resident_bytes: int | None = Field(default=None, gt=0)
    workspace_bytes: int = Field(default=0, ge=0)
    residency: Residency = "disabled"


class WorkerConfig(BaseModel):
    """Configure one device, its queue, and its eligible model releases."""

    model_config = ConfigDict(extra="forbid")

    runtime: Runtime
    image_release: str | None = Field(default=None, pattern=r"^\S+$")
    device: int = Field(default=0, ge=0)
    queue_size: int = Field(default=8, gt=0)
    headroom_bytes: int = Field(default=0, ge=0)
    max_reloads: int = Field(default=2, ge=0)
    watchdog_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)
    fault_file: Path | None = None
    models: dict[Identifier, ModelArtifact]


@dataclass(frozen=True)
class Prediction:
    """Represent a model's encoded response and media type."""

    body: bytes
    content_type: str = "application/json"


class LoadedModel(Protocol):
    """Define the operations available for a loaded model."""

    def predict(self, image: bytes) -> Prediction:
        """Execute an image request and encode the model result."""
        ...

    def close(self) -> None:
        """Release resources owned by this model instance."""
        ...


class Backend(Protocol):
    """Provide a runtime confined to the worker's device thread."""

    def load(self, artifact: ModelArtifact) -> LoadedModel:
        """Load the configured artifact on the selected device."""
        ...

    def free_bytes(self) -> int:
        """Return currently available device memory in bytes."""
        ...

    def reclaim_cache(self) -> None:
        """Release unused device cache before considering eviction."""
        ...

    def close(self) -> None:
        """Close the device runtime after all models are released."""
        ...


class WorkerError(Exception):
    """Report an expected worker failure to HTTP handlers."""

    status: int = 503


class MissingModel(WorkerError):
    """Report a model release absent from this worker inventory."""

    status = 404


class MemoryAdmissionError(WorkerError):
    """Report failure to reserve space or to inspect device memory safely."""


class DeviceCleanupError(WorkerError):
    """Report native resources whose ownership could not be released."""


class DeadlineExceeded(WorkerError):
    """Report a request that exhausted its execution budget."""

    status = 504


class InvalidImage(WorkerError):
    """Report an image that the model adapter cannot decode."""

    status = 422
