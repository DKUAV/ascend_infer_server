"""Load TorchNPU model adapters and execute static OM graphs through pyACL."""

from collections.abc import Callable
from contextlib import ExitStack
from ctypes import addressof, create_string_buffer
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol, cast

from inference_server.worker.contracts import (
    DeviceCleanupError,
    LoadedModel,
    ModelArtifact,
    Prediction,
)


class OmCodec(Protocol):
    """Convert images and static tensors at the model family's boundary."""

    def prepare(self, image: bytes) -> tuple[bytes, ...]:
        """Produce contiguous tensor bytes in OM input index order."""
        ...

    def finish(self, image: bytes, outputs: tuple[bytes, ...]) -> Prediction:
        """Encode the native result from OM output buffers in index order."""
        ...


def _factory(path: str) -> Callable[..., object]:
    """Resolve the trusted adapter factory named in the deployment manifest."""
    module, separator, name = path.partition(":")
    if not separator or not module or not name:
        raise ValueError("Adapter must be specified as module:factory")
    factory = getattr(import_module(module), name)
    if not callable(factory):
        raise TypeError("Adapter factory must be callable")
    return factory


class TorchBackend:
    """Run the model owner's device-specific adapters on TorchNPU."""

    def __init__(self, device: int) -> None:
        """Initialize TorchNPU on the worker's device thread."""
        import_module("torch_npu")
        self.torch: Any = import_module("torch")
        self.device = f"npu:{device}"
        self.torch.npu.set_device(self.device)

    def load(self, artifact: ModelArtifact) -> LoadedModel:
        """Build an adapter with its checkpoint and logical device name."""
        model = cast(
            LoadedModel, _factory(artifact.adapter)(artifact.artifact, self.device)
        )
        return TorchModel(self.torch, model)

    def free_bytes(self) -> int:
        """Return the device's available memory outside the allocator cache."""
        return int(self.torch.npu.mem_get_info(self.device)[0])

    def close(self) -> None:
        """Release cached allocations after all models have been closed."""
        self.torch.npu.empty_cache()

    def reclaim_cache(self) -> None:
        """Return unused allocator blocks to the device."""
        self.torch.npu.empty_cache()


class TorchModel:
    """Keep autograd and allocator handling around the model adapter."""

    def __init__(self, torch: Any, model: LoadedModel) -> None:
        """Store the native torch namespace and loaded adapter."""
        self.torch = torch
        self.model: LoadedModel | None = model

    def predict(self, image: bytes) -> Prediction:
        """Run the adapter with inference mode enabled."""
        assert self.model is not None
        with self.torch.inference_mode():
            try:
                return self.model.predict(image)
            finally:
                self.torch.npu.synchronize()

    def close(self) -> None:
        """Drop adapter references and release unused device cache."""
        try:
            if self.model is not None:
                self.model.close()
        finally:
            self.model = None
            self.torch.npu.empty_cache()


def _check(status: int, operation: str) -> None:
    """Raise a contextual error when CANN returns a nonzero status."""
    if status != 0:
        raise RuntimeError(f"{operation} failed with ACL status {status}")


class AscendBackend:
    """Own one AscendCL device context and load static OM artifacts."""

    def __init__(self, device: int) -> None:
        """Initialize AscendCL and bind a context to the device thread."""
        self.acl: Any = import_module("acl")
        acl = self.acl
        with ExitStack() as cleanup:
            _check(acl.init(), "acl.init")
            cleanup.callback(lambda: _check(acl.finalize(), "acl.finalize"))
            _check(acl.rt.set_device(device), "set_device")
            cleanup.callback(
                lambda: _check(acl.rt.reset_device(device), "reset_device")
            )
            context, status = acl.rt.create_context(device)
            _check(status, "create_context")
            cleanup.callback(
                lambda: _check(acl.rt.destroy_context(context), "destroy_context")
            )
            self.cleanup = cleanup.pop_all()

    def free_bytes(self) -> int:
        """Query bytes available from the HBM allocation pool."""
        free, _total, status = self.acl.rt.get_mem_info(1)
        _check(status, "get_mem_info")
        return int(free)

    def load(self, artifact: ModelArtifact) -> LoadedModel:
        """Create execution datasets and the configured codec for an OM."""
        codec = cast(OmCodec, _factory(artifact.adapter)(artifact.artifact))
        return AscendModel(self.acl, artifact.artifact, codec)

    def reclaim_cache(self) -> None:
        """OM buffers are released directly when their model is unloaded."""

    def close(self) -> None:
        """Release the context and the device on its owning thread."""
        self.cleanup.close()


def _check_cleanup(status: int, operation: str) -> None:
    """Report device cleanup failures distinctly from model failures."""
    if status != 0:
        raise DeviceCleanupError(f"{operation} failed with ACL status {status}")


class AscendModel:
    """Execute one static OM graph using reusable device buffers."""

    def __init__(self, acl: Any, artifact: Path, codec: OmCodec) -> None:
        """Load a graph and allocate its indexed input and output buffers."""
        self.acl = acl
        self.codec = codec
        with ExitStack() as cleanup:
            self.model_id, status = acl.mdl.load_from_file(str(artifact))
            _check(status, "load_from_file")
            cleanup.callback(
                lambda: _check_cleanup(acl.mdl.unload(self.model_id), "unload")
            )
            description = acl.mdl.create_desc()
            if not description:
                raise RuntimeError("create_desc failed")
            cleanup.callback(
                lambda: _check_cleanup(
                    acl.mdl.destroy_desc(description), "destroy_desc"
                )
            )
            _check(acl.mdl.get_desc(description, self.model_id), "get_desc")
            input_sizes = tuple(
                acl.mdl.get_input_size_by_index(description, index)
                for index in range(acl.mdl.get_num_inputs(description))
            )
            output_sizes = tuple(
                acl.mdl.get_output_size_by_index(description, index)
                for index in range(acl.mdl.get_num_outputs(description))
            )
            self.input, self.input_buffers = self._dataset(cleanup, input_sizes)
            self.output, self.output_buffers = self._dataset(cleanup, output_sizes)
            self.cleanup = cleanup.pop_all()

    def _dataset(
        self, cleanup: ExitStack, sizes: tuple[int, ...]
    ) -> tuple[int, list[tuple[int, int]]]:
        """Allocate static buffers and attach them to an ACL dataset."""
        acl = self.acl
        dataset = acl.mdl.create_dataset()
        if not dataset:
            raise RuntimeError("create_dataset failed")
        cleanup.callback(
            lambda: _check_cleanup(acl.mdl.destroy_dataset(dataset), "destroy_dataset")
        )
        buffers = []
        for size in sizes:
            if size <= 0:
                raise ValueError(
                    "Only OM models with fixed tensor buffer sizes are supported"
                )
            address, status = acl.rt.malloc(size, 0)
            _check(status, "malloc")
            cleanup.callback(
                lambda pointer=address: _check_cleanup(acl.rt.free(pointer), "free")
            )
            data_buffer = acl.create_data_buffer(address, size)
            if not data_buffer:
                raise RuntimeError("create_data_buffer failed")
            cleanup.callback(
                lambda buffer=data_buffer: _check_cleanup(
                    acl.destroy_data_buffer(buffer), "destroy_data_buffer"
                )
            )
            _, status = acl.mdl.add_dataset_buffer(dataset, data_buffer)
            _check(status, "add_dataset_buffer")
            buffers.append((address, size))
        return dataset, buffers

    def predict(self, image: bytes) -> Prediction:
        """Prepare inputs, execute synchronously, and decode the output buffers."""
        acl = self.acl
        inputs = self.codec.prepare(image)
        for data, (address, size) in zip(inputs, self.input_buffers, strict=True):
            if len(data) != size:
                raise ValueError(f"OM input needs {size} bytes, got {len(data)}")
            host = create_string_buffer(data, size)
            _check(acl.rt.memcpy(address, size, addressof(host), size, 1), "copy input")
        _check(acl.mdl.execute(self.model_id, self.input, self.output), "execute")
        outputs = []
        for address, size in self.output_buffers:
            host = create_string_buffer(size)
            _check(
                acl.rt.memcpy(addressof(host), size, address, size, 2), "copy output"
            )
            outputs.append(host.raw)
        return self.codec.finish(image, tuple(outputs))

    def close(self) -> None:
        """Destroy buffers and unload the graph exactly once."""
        self.cleanup.close()
