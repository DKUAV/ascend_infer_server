"""Expose worker control and inference without blocking the HTTP loop."""

import asyncio
from collections.abc import AsyncGenerator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from time import monotonic
from typing import cast

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

from inference_server.request_logging import InferenceRoute
from inference_server.worker.contracts import (
    Backend,
    Residency,
    WorkerConfig,
    WorkerError,
)
from inference_server.worker.device import DeviceWorker


class SetResidency(BaseModel):
    """Request the desired residency for one release."""

    residency: Residency


def create_worker_app(
    config: WorkerConfig,
    make_backend: Callable[[], Backend],
    progress: Callable[[str | None, bool], None] | None = None,
) -> FastAPI:
    """Create the HTTP service for a worker confined to one device thread."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[dict[str, object], None]:
        """Start and stop the runtime on the thread that owns its context."""
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as executor:
            worker = await loop.run_in_executor(
                executor, DeviceWorker, config, make_backend
            )
            try:
                await loop.run_in_executor(executor, worker.initialize_models, progress)
                if progress:
                    progress(None, worker.fatal)
                yield {"worker": worker, "executor": executor, "progress": progress}
            finally:
                await loop.run_in_executor(executor, worker.close)

    app = FastAPI(title="Ascend Vision Worker", lifespan=lifespan)

    @app.get("/internal/state")
    async def state(request: Request) -> dict[str, object]:
        """Return the latest completed device and model snapshot."""
        return cast(DeviceWorker, request.state.worker).snapshot

    @app.get("/healthz")
    async def health(request: Request) -> dict[str, str]:
        """Report whether the worker context is able to accept work."""
        if not cast(DeviceWorker, request.state.worker).snapshot["healthy"]:
            raise HTTPException(503, "Worker is unhealthy")
        return {"status": "ok"}

    @app.put("/internal/models/{name}/versions/{version}/residency")
    async def residency(
        name: str, version: str, desired: SetResidency, request: Request
    ) -> dict[str, str]:
        """Apply an idempotent residency change for a model release."""
        worker = cast(DeviceWorker, request.state.worker)

        def apply() -> None:
            """Apply the requested policy on the device thread."""
            worker.set_residency(name, version, desired.residency)

        await _submit(request, "", apply, model_name=name)
        return {"residency": desired.residency}

    inference = APIRouter(route_class=InferenceRoute)

    @inference.post(
        "/internal/models/{name}/versions/{version}/infer", response_class=Response
    )
    async def infer(name: str, version: str, request: Request) -> Response:
        """Return one model's native response and respect its queue deadline."""
        worker = cast(DeviceWorker, request.state.worker)
        try:
            timeout_ms = int(request.headers.get("x-inference-timeout-ms", "5000"))
        except ValueError as error:
            raise HTTPException(400, "Invalid inference timeout") from error
        if timeout_ms <= 0:
            raise HTTPException(504, "Request deadline exceeded")
        deadline = monotonic() + timeout_ms / 1000
        try:
            async with asyncio.timeout(max(0, deadline - monotonic())):
                image = await request.body()
                if not image:
                    raise HTTPException(400, "Image body is empty")
                queued = monotonic()

                def predict() -> Response:
                    """Call the model on the device thread and encode its native response."""
                    wait_ms = (monotonic() - queued) * 1000
                    result = worker.predict(
                        name,
                        version,
                        image,
                        deadline,
                        request_id=request.state.request_id,
                    )
                    return Response(
                        result.body,
                        headers={
                            "Content-Type": result.content_type,
                            "X-Worker-Queue-Ms": f"{wait_ms:.3f}",
                        },
                    )

                return await _submit(request, name, predict)
        except TimeoutError as error:
            raise HTTPException(504, "Request deadline exceeded") from error

    app.include_router(inference)
    return app


async def _submit[Result](
    request: Request,
    name: str,
    operation: Callable[[], Result],
    *,
    model_name: str | None = None,
) -> Result:
    """Reserve device work until it completes, even when HTTP exits early."""
    worker = cast(DeviceWorker, request.state.worker)
    executor = cast(ThreadPoolExecutor, request.state.executor)
    progress = cast(Callable[[str | None, bool], None] | None, request.state.progress)

    def run() -> Result:
        """Execute one device job and publish final queue and readiness state."""
        if progress:
            progress(model_name or name, False)
        try:
            return operation()
        finally:
            worker.finish(name)
            worker.snapshot = worker.state()
            if progress:
                progress(None, worker.fatal)

    try:
        worker.admit(name)
        future = asyncio.get_running_loop().run_in_executor(executor, run)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            future.add_done_callback(_consume_failure)
            raise
    except WorkerError as error:
        raise HTTPException(error.status, str(error)) from error


def _consume_failure[Result](future: asyncio.Future[Result]) -> None:
    """Retrieve a device error after the waiting HTTP task was cancelled."""
    if not future.cancelled():
        future.exception()
