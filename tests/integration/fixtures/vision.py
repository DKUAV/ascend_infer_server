"""Echo bytes at the test Worker's model adapter boundary."""

from pathlib import Path

from inference_server.worker.contracts import Prediction


class EchoModel:
    """Return an encoded binary response from an image payload."""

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
        """
        return Prediction(image, "application/octet-stream")

    def close(self) -> None:
        """Release the adapter without allocating native resources."""


def load_model(_artifact: Path, _device: str) -> EchoModel:
    """Create an echo adapter through the production Worker factory contract.

    Parameters
    ----------
    _artifact
        Configured checkpoint path, unused by the test adapter.
    _device
        Logical device, unused by the test adapter.

    Returns
    -------
    EchoModel
        Model that echoes incoming bytes.
    """
    return EchoModel()
