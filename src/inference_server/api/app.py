"""Serve the vision API and forward inference requests to workers."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Literal, cast

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ValidationError

from inference_server.api.config import GatewayConfig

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
    ) -> AsyncGenerator[dict[str, httpx.AsyncClient], None]:
        """Manage the shared worker client for one application lifetime.

        Parameters
        ----------
        _app
            Application whose lifecycle owns the client.

        Yields
        ------
        dict[str, httpx.AsyncClient]
            Request state containing the worker client.
        """
        async with httpx.AsyncClient(
            timeout=timeout, transport=transport, trust_env=False
        ) as client:
            yield {"worker_client": client}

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
        worker = str(config.service.workers[assignment.worker]).rstrip("/")
        endpoint = (
            f"{worker}/internal/models/{model_id}/versions/{assignment.version}/infer"
        )
        try:
            async with asyncio.timeout(timeout):
                upstream = await client.post(
                    endpoint,
                    content=image,
                    headers={
                        "Content-Type": content_type,
                        "X-Inference-Timeout-Ms": str(max(1, round(timeout * 1000))),
                    },
                )
        except (TimeoutError, httpx.TimeoutException) as error:
            raise HTTPException(
                status_code=504, detail="Worker request timed out"
            ) from error
        except httpx.RequestError as error:
            raise HTTPException(
                status_code=503, detail="Worker is unavailable"
            ) from error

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
