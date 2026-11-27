"""Serve the vision API and forward inference requests to workers."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from time import monotonic
from typing import Literal, cast

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ValidationError

from inference_server.api.config import GatewayConfig
from inference_server.placement.controller import Controller

type Availability = Literal["ready", "cold", "unavailable"]


class WorkerModelState(BaseModel):
    """Report the availability of one model release on a worker."""

    model_id: str
    version: str
    availability: Availability


class WorkerState(BaseModel):
    """Describe the models currently served by a worker."""

    models: list[WorkerModelState]


def create_app(
    config: GatewayConfig, *, transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    """Create a vision gateway for a validated initial placement.

    Parameters
    ----------
    config
        Model catalog, worker endpoints, and placement.
    transport
        Optional worker HTTP transport for integration testing.

    Returns
    -------
    FastAPI
        Configured ASGI application.
    """
    timeout = config.service.request_timeout_seconds

    @asynccontextmanager
    async def lifespan(
        _app: FastAPI,
    ) -> AsyncGenerator[dict[str, object], None]:
        """Manage the shared worker client for one application lifetime.

        Parameters
        ----------
        _app
            Application whose lifecycle owns the client.

        Yields
        ------
        dict[str, object]
            Request state containing the worker client and placement controller.
        """
        async with httpx.AsyncClient(
            timeout=timeout, transport=transport, trust_env=False
        ) as client:
            controller = (
                Controller(config, client) if config.service.worker_inventory else None
            )
            if controller is None:
                yield {"worker_client": client, "controller": None}
            else:
                await controller.start()
                task = asyncio.create_task(controller.run())
                try:
                    yield {"worker_client": client, "controller": controller}
                finally:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

    app = FastAPI(title="Ascend Inference Server", lifespan=lifespan)

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        """Report gateway liveness.

        Returns
        -------
        dict[str, str]
            Liveness status for the gateway process.
        """
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models(request: Request) -> dict[str, list[dict[str, str]]]:
        """List the catalog and report availability for each active release.

        Parameters
        ----------
        request
            Incoming request carrying the shared worker client.

        Returns
        -------
        dict[str, list[dict[str, str]]]
            Catalog of public model IDs, versions, tasks, and availability.
        """
        client = cast(httpx.AsyncClient, request.state.worker_client)
        controller = cast(Controller | None, request.state.controller)
        if controller is not None:
            return {
                "data": [
                    {
                        "id": name,
                        "version": release.version,
                        "task": release.task,
                        "availability": controller.availability(name),
                    }
                    for name, release in sorted(config.models.items())
                ]
            }
        workers = sorted(
            {assignment.worker for assignment in config.placement.values()}
        )
        states = await asyncio.gather(
            *(
                _worker_status(client, str(config.service.workers[worker]), timeout)
                for worker in workers
            )
        )
        availability = dict(zip(workers, states, strict=True))
        return {
            "data": [
                {
                    "id": model_id,
                    "version": release.version,
                    "task": release.task,
                    "availability": availability[config.placement[model_id].worker].get(
                        (model_id, release.version), "unavailable"
                    ),
                }
                for model_id, release in sorted(config.models.items())
            ]
        }

    @app.post("/v1/vision/{model_id}/infer", response_class=Response)
    async def infer(model_id: str, request: Request) -> Response:
        """Send a raw image to the worker assigned to the model release.

        Parameters
        ----------
        model_id
            Public model ID in the initial placement.
        request
            Incoming request with a JPEG or PNG body.

        Returns
        -------
        Response
            The worker's status code, content type, and response body.

        Raises
        ------
        HTTPException
            The request is invalid or the worker connection fails.
        """
        started = monotonic()
        assignment = config.placement.get(model_id)
        if assignment is None:
            raise HTTPException(status_code=404, detail="Unknown model")
        content_type = (
            request.headers.get("content-type", "").partition(";")[0].strip().lower()
        )
        if content_type not in {"image/jpeg", "image/png"}:
            raise HTTPException(status_code=415, detail="Expected a JPEG or PNG image")
        image = await request.body()
        if not image:
            raise HTTPException(status_code=400, detail="Image body is empty")

        client = cast(httpx.AsyncClient, request.state.worker_client)
        controller = cast(Controller | None, request.state.controller)
        revision = controller.revision if controller is not None else None
        key = (model_id, assignment.version, assignment.worker)
        if controller is not None:
            admitted = controller.acquire(model_id)
            if admitted is None:
                controller.observe(model_id, monotonic() - started, False, len(image))
                raise HTTPException(
                    status_code=503, detail="No model instance is ready"
                )
            key = admitted
        _, version, worker_name = key
        base = str(config.service.workers[worker_name]).rstrip("/")
        endpoint = f"{base}/internal/models/{model_id}/versions/{version}/infer"
        profile = config.models[model_id].profile
        total_budget = (
            min(timeout, profile.deadline_seconds)
            if profile and profile.deadline_seconds
            else timeout
        )
        remaining = total_budget - (monotonic() - started)
        successful = False
        wait_seconds = 0.0
        try:
            if remaining <= 0:
                raise TimeoutError("Request deadline exceeded")
            async with asyncio.timeout(remaining):
                upstream = await client.post(
                    endpoint,
                    content=image,
                    headers={
                        "Content-Type": content_type,
                        "X-Inference-Timeout-Ms": str(max(1, round(remaining * 1000))),
                    },
                )
            successful = upstream.is_success
            with suppress(ValueError):
                wait_seconds = (
                    float(upstream.headers.get("X-Worker-Queue-Ms", "0")) / 1000
                )
        except (TimeoutError, httpx.TimeoutException) as error:
            raise HTTPException(
                status_code=504, detail="Worker request timed out"
            ) from error
        except httpx.RequestError as error:
            raise HTTPException(
                status_code=503, detail="Worker is unavailable"
            ) from error
        finally:
            if controller is not None:
                controller.release(key)
                controller.observe(
                    model_id,
                    monotonic() - started,
                    successful,
                    len(image),
                    revision=revision,
                    queued=wait_seconds,
                )

        upstream_type = upstream.headers.get("content-type")
        headers = {"Content-Type": upstream_type} if upstream_type is not None else None
        return Response(
            content=upstream.content, status_code=upstream.status_code, headers=headers
        )

    return app


async def _worker_status(
    client: httpx.AsyncClient, worker: str, timeout: float
) -> dict[tuple[str, str], Availability]:
    """Read the readiness of each published model version on one worker.

    Parameters
    ----------
    client
        Shared worker HTTP client.
    worker
        Base endpoint of the worker.
    timeout
        Maximum time to wait for the status response, in seconds.

    Returns
    -------
    dict[tuple[str, str], Availability]
        Status by model ID and version. An unreachable or invalid worker yields
        an empty mapping.
    """
    try:
        async with asyncio.timeout(timeout):
            response = await client.get(f"{worker.rstrip('/')}/internal/state")
        response.raise_for_status()
        state = WorkerState.model_validate_json(response.content)
    except (TimeoutError, httpx.HTTPError, ValidationError):
        return {}
    return {
        (model.model_id, model.version): model.availability for model in state.models
    }
