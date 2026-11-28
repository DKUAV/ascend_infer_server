"""Exercise the real HTTP services and proxy on a Docker network without NPUs."""

import json
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import httpx
import pytest


@pytest.fixture(scope="module")
def compose() -> Iterator[Callable[..., str]]:
    """Start an isolated Compose project and destroy its containers and volumes.

    Yields
    ------
    Callable[..., str]
        Compose command runner scoped to this test project.
    """
    project = f"inference-ci-{uuid4().hex[:12]}"
    manifest = Path(__file__).with_name("compose.yaml").resolve()
    prefix = ("docker", "compose", "-p", project, "-f", str(manifest))

    def run(*args: str) -> str:
        """Run a command against this project's services.

        Parameters
        ----------
        *args
            Subcommand and its arguments.

        Returns
        -------
        str
            Standard output without leading or trailing whitespace.

        Raises
        ------
        subprocess.CalledProcessError
            Compose failed to run the requested command.
        """
        return subprocess.run(
            (*prefix, *args), check=True, timeout=240, text=True, stdout=subprocess.PIPE
        ).stdout.strip()

    try:
        run("build", "api")
        run("up", "--detach", "--no-build")
        yield run
    finally:
        try:
            subprocess.run((*prefix, "logs", "--no-color"), timeout=20, check=False)
        finally:
            try:
                run("down", "--volumes", "--timeout", "5")
            finally:
                subprocess.run(
                    ("docker", "image", "rm", f"{project}-services"),
                    timeout=20,
                    check=False,
                )


@pytest.fixture(scope="module")
def stack(compose: Callable[..., str]) -> Iterator[httpx.Client]:
    """Connect to Nginx through a randomly assigned local port.

    Parameters
    ----------
    compose
        Runner for the isolated test project.

    Yields
    ------
    httpx.Client
        HTTP client connected to the public port.
    """
    address = compose("port", "nginx", "8080")
    with httpx.Client(
        base_url=f"http://{address}", timeout=8, trust_env=False
    ) as client:
        wait_for_catalog(client, {"vision": "ready", "test-vlm": "ready"})
        yield client


def wait_for_catalog(client: httpx.Client, expected: dict[str, str]) -> None:
    """Poll the public catalog until every expected availability is reported.

    Parameters
    ----------
    client
        HTTP client connected to the public port.
    expected
        Expected availability by public model ID.
    """
    deadline = monotonic() + 30
    observed: object = None
    while monotonic() < deadline:
        try:
            response = client.get("/v1/models", timeout=2)
            observed = response.text
            if response.is_success:
                availability = {
                    model["id"]: model["availability"]
                    for model in response.json()["data"]
                }
                if all(
                    availability.get(name) == state for name, state in expected.items()
                ):
                    return
        except httpx.TransportError as error:
            observed = error
        sleep(0.1)
    pytest.fail(f"Expected catalog {expected}, last response was {observed!s}")


def test_vision_round_trip(stack: httpx.Client) -> None:
    """Forward binary input through Nginx to a real Gateway and Worker.

    Parameters
    ----------
    stack
        HTTP client connected to the public port.
    """
    image = bytes(range(256)) * 4
    response = stack.post(
        "/v1/vision/vision/infer", content=image, headers={"Content-Type": "image/png"}
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/octet-stream"
    assert response.content == image
    assert stack.get("/internal/state").status_code == 404


def test_chat_streaming(stack: httpx.Client) -> None:
    """Receive the first event through Nginx before the upstream finishes.

    Parameters
    ----------
    stack
        HTTP client connected to the public port.
    """
    payload = {
        "model": "test-vlm",
        "stream": True,
        "messages": [{"role": "user", "content": "describe this"}],
    }
    path = "/v1/chat/completions"
    with stack.stream(
        "POST",
        path,
        params={"source": "integration"},
        headers={"X-Test-Client": "sse"},
        json=payload,
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        lines = response.iter_lines()
        first = next(lines)
        assert first.startswith("data: ")
        assert json.loads(first.removeprefix("data: ")) == {
            "body": payload,
            "query": "integration",
            "header": "sse",
        }
        assert next(lines) == ""
        assert stack.post(path, params={"release": "true"}).status_code == 204
        assert list(lines) == ["data: [DONE]", ""]
