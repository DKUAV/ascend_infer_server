"""Serialize model residency and requests on one device."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from threading import Lock
from time import monotonic

from inference_server.logger import logger
from inference_server.worker.contracts import (
    Backend,
    DeadlineExceeded,
    DeviceCleanupError,
    InvalidImage,
    LoadedModel,
    MemoryAdmissionError,
    MissingModel,
    ModelArtifact,
    Prediction,
    Residency,
    WorkerConfig,
    WorkerError,
)


@dataclass
class ModelSlot:
    """Track the device-thread state for one versioned artifact."""

    artifact: ModelArtifact
    residency: Residency = "disabled"
    model: LoadedModel | None = None
    last_used: float = 0
    failures: int = 0
    completed: int = 0
    execution_seconds: float = 0
    cold_starts: int = 0


class DeviceWorker:
    """Own model handles and resource admission for one card."""

    def __init__(
        self, config: WorkerConfig, make_backend: Callable[[], Backend]
    ) -> None:
        """Initialize device state on the dedicated execution thread."""
        self.config = config
        self.backend = make_backend()
        self.models = {
            name: ModelSlot(artifact) for name, artifact in config.models.items()
        }
        self.pending: dict[str, int] = {}
        self.pending_lock = Lock()
        self.fatal = False
        self.progress: Callable[[str | None, bool], None] | None = None
        self.snapshot = self.state()

    def initialize_models(
        self, progress: Callable[[str | None, bool], None] | None = None
    ) -> None:
        """Warm standalone placements and isolate individual startup failures."""
        self.progress = progress
        if self.fatal:
            return
        for name, slot in self.models.items():
            if progress:
                progress(name, False)
            try:
                self.set_residency(name, slot.artifact.version, slot.artifact.residency)
            except WorkerError:
                logger.exception(
                    "Could not initialize {}@{}", name, slot.artifact.version
                )
            if self.fatal:
                if progress:
                    progress(None, True)
                break
        self.snapshot = self.state()

    def admit(self, name: str) -> None:
        """Reserve a bounded queue slot for an admitted request."""
        with self.pending_lock:
            if sum(self.pending.values()) >= self.config.queue_size:
                raise WorkerError("Worker queue is full")
            self.pending[name] = self.pending.get(name, 0) + 1

    def finish(self, name: str) -> None:
        """Release the queue slot after device completion."""
        with self.pending_lock:
            count = self.pending[name]
            if count == 1:
                del self.pending[name]
            else:
                self.pending[name] = count - 1

    def set_residency(self, name: str, version: str, policy: Residency) -> None:
        """Warm, enable, or retire a model version on this card."""
        slot = self._slot(name, version)
        previous = slot.residency
        if policy == "disabled":
            with self.pending_lock:
                if self.pending.get(name):
                    raise WorkerError("Model has pending requests")
                slot.residency = "disabled"
            self._unload(slot)
        elif policy == "resident":
            workspace = self._resident_workspace(slot.artifact.workspace_bytes)
            was_loaded = slot.model is not None
            self._load(name, slot, workspace)
            try:
                self._ensure_capacity(name, workspace)
            except Exception:
                if not was_loaded:
                    self._unload(slot)
                raise
            slot.residency = policy
        else:
            slot.residency = policy
        if previous != policy:
            logger.info(
                "Residency model={} version={} from={} to={}",
                name,
                version,
                previous,
                policy,
            )

    def predict(
        self,
        name: str,
        version: str,
        image: bytes,
        deadline: float,
        *,
        request_id: str = "-",
    ) -> Prediction:
        """Run inference with deadline and device-memory admission.

        Parameters
        ----------
        name, version
            Requested model release.
        image
            Encoded input image.
        deadline
            Absolute monotonic time limit for admission.
        request_id
            Correlation ID supplied by the HTTP handler.

        Returns
        -------
        Prediction
            Encoded output from the model.

        Raises
        ------
        WorkerError
            The request could not be admitted or executed.
        """
        self._check_deadline(deadline)
        slot = self._slot(name, version)
        if slot.residency == "disabled":
            raise WorkerError("Model is unavailable")
        if slot.model is None:
            self._load(
                name, slot, self._resident_workspace(slot.artifact.workspace_bytes)
            )
            slot.cold_starts += 1
        self._check_deadline(deadline)
        self._ensure_capacity(name, slot.artifact.workspace_bytes)
        self._check_deadline(deadline)
        model = slot.model
        assert model is not None
        started = monotonic()
        try:
            prediction = model.predict(image)
        except InvalidImage:
            raise
        except Exception as error:
            slot.failures += 1
            logger.exception(
                "Inference failed for {}@{} request_id={}", name, version, request_id
            )
            self._unload(slot)
            raise WorkerError("Model execution failed") from error
        slot.failures = 0
        slot.last_used = monotonic()
        slot.completed += 1
        slot.execution_seconds += slot.last_used - started
        logger.debug(
            "Executed request_id={} model={} version={} execution_ms={:.1f}",
            request_id,
            name,
            version,
            (slot.last_used - started) * 1000,
        )
        return prediction

    def state(self) -> dict[str, object]:
        """Snapshot model availability and measured device progress."""
        free_bytes = 0
        if not self.fatal:
            if self.progress:
                self.progress("", False)
            try:
                free_bytes = self.backend.free_bytes()
            except Exception:  # noqa: BLE001 - Driver failures mark the device unhealthy.
                self.fatal = True
                logger.exception("Could not read device memory")
        entries = []
        for name, slot in self.models.items():
            availability = "unavailable"
            if not self.fatal and slot.residency != "disabled":
                if slot.model is not None:
                    availability = "ready"
                elif slot.failures <= self.config.max_reloads:
                    availability = "cold"
            entries.append(
                {
                    "model_id": name,
                    "version": slot.artifact.version,
                    "artifact_release": slot.artifact.artifact_release,
                    "availability": availability,
                    "residency": slot.residency,
                    "completed": slot.completed,
                    "execution_seconds": slot.execution_seconds,
                    "cold_starts": slot.cold_starts,
                }
            )
        return {
            "runtime": self.config.runtime,
            "image_release": self.config.image_release,
            "healthy": not self.fatal,
            "free_bytes": free_bytes,
            "headroom_bytes": self.config.headroom_bytes,
            "models": entries,
        }

    def close(self) -> None:
        """Release models and the runtime on the owning device thread."""
        with ExitStack() as cleanup:
            cleanup.callback(self.backend.close)
            for slot in self.models.values():
                cleanup.callback(self._unload, slot)

    def _slot(self, name: str, version: str) -> ModelSlot:
        """Find an eligible release on a healthy device."""
        if self.fatal:
            raise WorkerError("Worker runtime needs restarting")
        slot = self.models.get(name)
        if slot is None or slot.artifact.version != version:
            raise MissingModel("Unknown model version")
        return slot

    def _load(self, name: str, slot: ModelSlot, workspace: int) -> None:
        """Admit the load and publish a handle only after successful warmup."""
        if slot.model is not None:
            return
        if slot.failures > self.config.max_reloads:
            raise WorkerError("Model recovery attempts exhausted")
        artifact = slot.artifact
        started = monotonic()
        resident_bytes = artifact.resident_bytes or artifact.load_bytes
        self._ensure_capacity(
            name, max(artifact.load_bytes, resident_bytes + workspace)
        )
        try:
            slot.model = self.backend.load(artifact)
            self._ensure_capacity(name, workspace)
            slot.model.predict(artifact.sample.read_bytes())
        except MemoryAdmissionError:
            self._unload(slot)
            raise
        except Exception as error:
            slot.failures += 1
            logger.exception("Warmup failed for {}@{}", name, slot.artifact.version)
            if isinstance(error, DeviceCleanupError):
                self.fatal = True
            self._unload(slot)
            raise WorkerError("Model load or warmup failed") from error
        slot.last_used = monotonic()
        logger.info(
            "Model warmed model={} version={} elapsed_ms={:.1f}",
            name,
            artifact.version,
            (slot.last_used - started) * 1000,
        )

    def _resident_workspace(self, workspace: int) -> int:
        """Preserve room for the largest workspace among pinned models."""
        return max(
            workspace,
            max(
                (
                    slot.artifact.workspace_bytes
                    for slot in self.models.values()
                    if slot.residency == "resident"
                ),
                default=0,
            ),
        )

    def _ensure_capacity(self, name: str, extra: int) -> None:
        """Reclaim idle on-demand models until an allocation fits the budget."""
        if self.progress:
            self.progress("", False)
        required = extra + self.config.headroom_bytes
        try:
            if self.backend.free_bytes() < required:
                self.backend.reclaim_cache()
            while self.backend.free_bytes() < required:
                with self.pending_lock:
                    eligible = [
                        (key, slot)
                        for key, slot in self.models.items()
                        if key != name
                        and slot.residency == "on_demand"
                        and slot.model is not None
                        and not self.pending.get(key)
                    ]
                    if not eligible:
                        raise MemoryAdmissionError("Insufficient device memory")
                    evicted, slot = min(eligible, key=lambda item: item[1].last_used)
                    model, slot.model = slot.model, None
                assert model is not None
                self._release(model)
                logger.info(
                    "Evicted model={} version={} for={} required_bytes={:d}",
                    evicted,
                    slot.artifact.version,
                    name,
                    required,
                )
        except MemoryAdmissionError:
            raise
        except Exception as error:
            self.fatal = True
            logger.exception("Could not verify device memory admission")
            raise MemoryAdmissionError("Worker runtime needs restarting") from error
        if self.progress:
            self.progress(name, False)

    def _unload(self, slot: ModelSlot) -> None:
        """Remove the handle and release this model's device resources."""
        model, slot.model = slot.model, None
        if model is not None:
            self._release(model)

    def _release(self, model: LoadedModel) -> None:
        """Mark the device unhealthy if ownership cannot be released safely."""
        try:
            model.close()
        except Exception as error:
            self.fatal = True
            logger.exception("Could not release device resources")
            raise WorkerError("Worker runtime needs restarting") from error

    @staticmethod
    def _check_deadline(deadline: float) -> None:
        """Return a timeout before starting additional device work."""
        if monotonic() >= deadline:
            raise DeadlineExceeded("Request deadline exceeded")
