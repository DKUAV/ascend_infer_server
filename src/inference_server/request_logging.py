"""Correlate vision inference outcomes across the gateway and device worker."""

import asyncio
import re
from collections.abc import Callable, Coroutine
from time import monotonic
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, Request, Response
from fastapi.routing import APIRoute
from starlette.requests import ClientDisconnect

from inference_server.logger import logger


class InferenceRoute(APIRoute):
    """Record a single completion event for each inference HTTP handler."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        """Wrap the endpoint without reading or buffering the request body.

        Returns
        -------
        Callable
            Handler that propagates the request ID and records the result.
        """
        endpoint = super().get_route_handler()

        async def handle(request: Request) -> Response:
            """Invoke one inference endpoint and attach its correlation ID.

            Parameters
            ----------
            request
                Incoming gateway or worker inference request.

            Returns
            -------
            Response
                Original endpoint response with its request ID.

            Raises
            ------
            HTTPException
                Original HTTP error with the same request ID.
            """
            started = monotonic()
            supplied = request.headers.get("X-Request-ID", "")
            request_id = (
                supplied
                if re.fullmatch(r"[A-Za-z0-9._-]{1,64}", supplied)
                else uuid4().hex
            )
            request.state.request_id = request_id
            status: int | None = None
            outcome = "failed"
            try:
                response = await endpoint(request)
                status = response.status_code
                outcome = "response"
                response.headers["X-Request-ID"] = request_id
                return response
            except HTTPException as error:
                status = error.status_code
                outcome = type(error.__cause__ or error).__name__
                error.headers = {**(error.headers or {}), "X-Request-ID": request_id}
                raise
            except (asyncio.CancelledError, ClientDisconnect):
                outcome = "interrupted"
                raise
            finally:
                params = request.path_params
                logger.log(
                    "INFO" if status is not None and status < 400 else "WARNING",
                    "Inference request_id={} model={!r} version={!r} worker={} "
                    "status={} elapsed_ms={:.1f} outcome={}",
                    request_id,
                    params.get("model_id", params.get("name")),
                    getattr(request.state, "model_version", params.get("version")),
                    getattr(request.state, "target_worker", "-"),
                    status,
                    (monotonic() - started) * 1000,
                    outcome,
                )

        return handle
