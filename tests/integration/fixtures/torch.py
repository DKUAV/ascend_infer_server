"""Provide the TorchNPU calls used by the test Worker on a CPU host."""

from contextlib import nullcontext


class Device:
    """Report a fixed memory budget without a native device."""

    @staticmethod
    def set_device(_name: str) -> None:
        """Accept the logical NPU selection.

        Parameters
        ----------
        _name
            Device name supplied by the runtime.
        """

    @staticmethod
    def mem_get_info(_name: str) -> tuple[int, int]:
        """Return the free and total simulated memory in bytes.

        Parameters
        ----------
        _name
            Device name supplied by the runtime.

        Returns
        -------
        tuple[int, int]
            Free and total bytes.
        """
        return 100, 100

    @staticmethod
    def empty_cache() -> None:
        """Allow the runtime to reclaim an empty cache."""

    @staticmethod
    def synchronize() -> None:
        """Complete synchronous adapter work."""


npu = Device
inference_mode = nullcontext
