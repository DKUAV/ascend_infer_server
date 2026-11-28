"""Serve test chat events with explicit control over the final event."""

import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse


def create_app() -> FastAPI:
    """Create a VLM upstream with a model list and a gated SSE reply.

    Returns
    -------
    FastAPI
        Application served on the Compose network.
    """
    app = FastAPI()
    finish = asyncio.Event()

    @app.get("/v1/models")
    async def models() -> dict[str, list[dict[str, str]]]:
        """Advertise the test model to the real Gateway.

        Returns
        -------
        dict[str, list[dict[str, str]]]
            OpenAI-compatible model listing.
        """
        return {"data": [{"id": "test-vlm"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request, release: bool = False) -> Response:
        """Echo request data, then wait for a separate request to finish the stream.

        Parameters
        ----------
        request
            Chat request proxied by Nginx.
        release
            Allow the open stream to complete.

        Returns
        -------
        Response
            SSE response for a chat request or acknowledgement of release.
        """
        if release:
            finish.set()
            return Response(status_code=204)

        finish.clear()
        payload = {
            "body": await request.json(),
            "query": request.query_params.get("source"),
            "header": request.headers.get("x-test-client"),
        }

        async def chunks() -> AsyncIterator[bytes]:
            """Hold the final event until the client has observed the first one.

            Yields
            ------
            bytes
                The echo event and then the end of stream marker.
            """
            yield f"data: {json.dumps(payload)}\n\n".encode()
            await asyncio.wait_for(finish.wait(), timeout=30)
            yield b"data: [DONE]\n\n"

        return StreamingResponse(chunks(), media_type="text/event-stream")

    return app
