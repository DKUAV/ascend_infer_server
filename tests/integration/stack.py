"""Exercise the real HTTP services and proxy on a Docker network without NPUs."""

import json
import subprocess
from collections.abc import Callable, Iterator
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import httpx
import pytest
import yaml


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
        wait_for_catalog(
            client, {"vision": "ready", "fragile": "ready", "test-vlm": "ready"}
        )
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


def infer(client: httpx.Client, model: str, image: bytes) -> httpx.Response:
    """Send one binary inference request to Nginx.

    Parameters
    ----------
    client
        HTTP client connected to the public port.
    model
        Public vision model ID.
    image
        Request bytes supplied to the test adapter.

    Returns
    -------
    httpx.Response
        Public response, including any routing or timeout error.
    """
    return client.post(
        f"/v1/vision/{model}/infer",
        content=image,
        headers={"Content-Type": "image/png"},
    )


def test_vision_round_trip(stack: httpx.Client) -> None:
    """Forward binary input through Nginx to a real Gateway and Worker.

    Parameters
    ----------
    stack
        HTTP client connected to the public port.
    """
    image = bytes(range(256)) * 4
    response = infer(stack, "vision", image)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/octet-stream"
    assert response.content == image
    assert stack.get("/internal/state").status_code == 404


@pytest.mark.usefixtures("stack")
def test_worker_health_probe_uses_loopback(compose: Callable[..., str]) -> None:
    """Run the production probe with a deliberately unusable HTTP proxy.

    Parameters
    ----------
    compose
        Runner for the isolated test project with a ready Worker.
    """
    deployment = Path(__file__).resolve().parents[2] / "deploy" / "compose.yaml"
    config = yaml.safe_load(deployment.read_text(encoding="utf-8"))
    mode, *probe = config["x-worker"]["healthcheck"]["test"]
    assert mode == "CMD"
    compose(
        "exec",
        "-T",
        "-e",
        "http_proxy=http://127.0.0.1:1",
        "-e",
        "no_proxy=",
        "worker",
        *probe,
    )


@pytest.mark.usefixtures("stack")
def test_worker_reports_release_identity(compose: Callable[..., str]) -> None:
    """Check that the launched Worker reports the Compose image and catalog artifacts.

    Parameters
    ----------
    compose
        Runner for the isolated test project with a ready Worker.
    """
    services = json.loads(compose("config", "--format", "json"))["services"]
    state = json.loads(
        compose(
            "exec",
            "-T",
            "worker",
            "python",
            "-c",
            "import httpx; print(httpx.get('http://127.0.0.1:8001/internal/state', "
            "trust_env=False).raise_for_status().text)",
        )
    )
    assert state["image_release"] == services["worker"]["image"]
    releases = {
        model["model_id"]: model["artifact_release"] for model in state["models"]
    }
    assert releases["vision"] == "vision-fixture-1"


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


def test_gateway_routes_recover_after_worker_outage(
    stack: httpx.Client, compose: Callable[..., str]
) -> None:
    """Withdraw routes while the Worker is stopped and restore them on startup.

    Parameters
    ----------
    stack
        HTTP client connected to the public port.
    compose
        Runner for the isolated test project.
    """
    compose("stop", "--timeout", "5", "worker")
    try:
        wait_for_catalog(
            stack,
            {"vision": "unavailable", "fragile": "unavailable", "test-vlm": "ready"},
        )
        response = infer(stack, "vision", b"offline")
        assert response.status_code == 503
        assert response.json() == {"detail": "No model instance is ready"}
    finally:
        compose("start", "worker")
    wait_for_catalog(stack, {"vision": "ready"})
    recovered = infer(stack, "vision", b"recovered")
    assert recovered.status_code == 200
    assert recovered.content == b"recovered"


def test_supervisor_restarts_and_quarantines_failing_release(
    stack: httpx.Client, compose: Callable[..., str]
) -> None:
    """Restart after a crash and a stall, then isolate the repeatedly failing release.

    Parameters
    ----------
    stack
        HTTP client connected to the public port.
    compose
        Runner for the isolated test project.
    """
    wait_for_catalog(stack, {"fragile": "ready"})
    container = compose("ps", "--quiet", "worker")
    assert container

    def wait_for_restart(count: int) -> None:
        """Wait for Docker to restart the original container and for warmup to finish.

        Parameters
        ----------
        count
            Expected number of automatic restarts for the original container.
        """
        deadline = monotonic() + 30
        observed = ""
        while monotonic() < deadline:
            observed = subprocess.check_output(
                (
                    "docker",
                    "inspect",
                    "--format",
                    "{{.RestartCount}} {{.State.Status}} {{.State.Health.Status}}",
                    container,
                ),
                text=True,
                timeout=5,
            ).strip()
            if observed == f"{count} running healthy":
                return
            sleep(0.2)
        health = subprocess.check_output(
            ("docker", "inspect", "--format", "{{json .State.Health.Log}}", container),
            text=True,
            timeout=5,
        ).strip()
        pytest.fail(
            f"Expected {count} restarts and a healthy Worker, got {observed!r}. "
            f"Last health probe: {(json.loads(health) or [])[-1:]!r}"
        )

    crash = infer(stack, "fragile", b"crash")
    assert crash.status_code == 503
    assert crash.json() == {"detail": "Worker is unavailable"}
    wait_for_restart(1)
    wait_for_catalog(stack, {"vision": "ready", "fragile": "ready"})
    resumed = infer(stack, "fragile", b"resumed")
    assert resumed.status_code == 200
    assert resumed.content == b"resumed"

    assert infer(stack, "fragile", b"stall").status_code == 504
    wait_for_restart(2)
    wait_for_catalog(stack, {"vision": "ready", "fragile": "unavailable"})
    suspended = infer(stack, "fragile", b"suspended")
    assert suspended.status_code == 503
    assert suspended.json() == {"detail": "No model instance is ready"}
    healthy = infer(stack, "vision", b"healthy")
    assert healthy.status_code == 200
    assert healthy.content == b"healthy"

    release = sha256(b"fragile@1").hexdigest()
    assert json.loads(compose("exec", "-T", "worker", "cat", "/state/faults.json")) == {
        release: 2
    }
    assert "Device thread stopped making progress" in compose(
        "logs", "--no-color", "worker"
    )
