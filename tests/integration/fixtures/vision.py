"""Echo bytes and inject native process failures at a test adapter boundary."""

import os
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from inference_server.worker.contracts import Prediction


@dataclass(frozen=True)
class EchoModel:
    """Return image bytes or simulate a native failure for the fragile model.

    Parameters
    ----------
    allows_faults
        Enable fault injection for this adapter instance.
    """

    allows_faults: bool

    def predict(self, image: bytes) -> Prediction:
        """Return the input bytes with their test response media type.

        Parameters
        ----------
        image
            Payload forwarded by the Gateway.

        Returns
        -------
        Prediction
            Unchanged binary result.

        Notes
        -----
        Only the fragile model treats test control payloads as a hard device
        subprocess exit or an execution call that never returns.
        """
        if self.allows_faults:
            if image == b"crash":
                os._exit(42)
            if image == b"stall":
                Event().wait()
        return Prediction(image, "application/octet-stream")

    def close(self) -> None:
        """Release the adapter without allocating native resources."""


def load_model(artifact: Path, _device: str) -> EchoModel:
    """Create an echo adapter through the production Worker factory contract.

    Parameters
    ----------
    artifact
        Configured checkpoint whose stem identifies the fragile model.
    _device
        Logical device, unused by the test adapter.

    Returns
    -------
    EchoModel
        Model that echoes incoming bytes.
    """
    return EchoModel(allows_faults=artifact.stem == "fragile")
