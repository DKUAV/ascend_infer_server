"""Exercise the PyACL execution and rollback contract with CPU memory."""

from ctypes import addressof, create_string_buffer, memmove
from pathlib import Path
from types import SimpleNamespace

import pytest

from inference_server.worker.contracts import DeviceCleanupError, Prediction
from inference_server.worker.runtimes import AscendModel


class Codec:
    """Use one four-byte tensor and return a raw encoded response."""

    def prepare(self, image: bytes) -> tuple[bytes, ...]:
        """Treat the input bytes as the already encoded static tensor."""
        return (image,)

    def finish(self, image: bytes, outputs: tuple[bytes, ...]) -> Prediction:
        """Return the result of the fake graph in native form."""
        return Prediction(outputs[0], "application/octet-stream")


def test_om_copies_indexed_buffers_and_releases_resources() -> None:
    """Run an indexed graph and free both buffer allocations on close."""
    keep_alive = [create_string_buffer(4), create_string_buffer(4)]
    available = [addressof(buffer) for buffer in keep_alive]
    active: set[int] = set()
    destroyed: list[str] = []

    def allocate(size: int, _policy: int) -> tuple[int, int]:
        """Allocate the next fake device address."""
        assert size == 4
        address = available.pop(0)
        active.add(address)
        return address, 0

    def free(address: int) -> int:
        """Release one address exactly once."""
        active.remove(address)
        return 0

    def copy(dst: int, dst_size: int, src: int, size: int, kind: int) -> int:
        """Mimic CANN's directional, bounded memory copy."""
        assert size == dst_size == 4
        assert (dst in active, src in active) == {1: (True, False), 2: (False, True)}[
            kind
        ]
        memmove(dst, src, size)
        return 0

    def execute(_model: int, inputs: list[int], outputs: list[int]) -> int:
        """Copy the input device tensor to the output device tensor."""
        assert len(inputs) == len(outputs) == 1 and {inputs[0], outputs[0]} <= active
        memmove(outputs[0], inputs[0], 4)
        return 0

    def add_buffer(dataset: list[int], address: int) -> tuple[list[int], int]:
        """Preserve the pyACL result tuple and buffer ordering."""
        dataset.append(address)
        return dataset, 0

    def destroy(name: str) -> int:
        """Record native resource ownership release."""
        destroyed.append(name)
        return 0

    class Dataset(list[int]):
        """Act as a truthy native handle before buffers are added."""

        def __bool__(self) -> bool:
            """Keep an empty dataset valid."""
            return True

    mdl = SimpleNamespace(
        load_from_file=lambda _name: (0, 0),
        unload=lambda _id: destroy("model"),
        create_desc=lambda: 1,
        destroy_desc=lambda _desc: destroy("description"),
        get_desc=lambda *_: 0,
        get_num_inputs=lambda _desc: 1,
        get_num_outputs=lambda _desc: 1,
        get_input_size_by_index=lambda *_: 4,
        get_output_size_by_index=lambda *_: 4,
        create_dataset=Dataset,
        destroy_dataset=lambda _dataset: destroy("dataset"),
        add_dataset_buffer=add_buffer,
        execute=execute,
    )
    acl = SimpleNamespace(
        mdl=mdl,
        rt=SimpleNamespace(malloc=allocate, free=free, memcpy=copy),
        create_data_buffer=lambda address, _size: address,
        destroy_data_buffer=lambda _address: destroy("buffer"),
    )
    graph = AscendModel(acl, Path("example.om"), Codec())
    assert graph.predict(b"DATA") == Prediction(b"DATA", "application/octet-stream")
    graph.close()
    graph.close()
    assert not active
    assert destroyed.count("buffer") == 2
    assert destroyed[-1] == "model"


def test_om_unload_failure_during_constructor_rollback() -> None:
    """Escalate a native rollback failure to device-level recovery."""
    mdl = SimpleNamespace(
        load_from_file=lambda _name: (1, 0),
        create_desc=lambda: None,
        unload=lambda _id: 9,
    )
    with pytest.raises(DeviceCleanupError, match="unload"):
        AscendModel(SimpleNamespace(mdl=mdl), Path("unusable.om"), Codec())
