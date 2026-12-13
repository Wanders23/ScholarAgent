"""Server-Sent Events 工具：把 async 事件生成器转成浏览器可消费的流。"""
from __future__ import annotations

import json
from typing import AsyncIterator

from fastapi.responses import StreamingResponse


def sse_response(gen: AsyncIterator[dict]) -> StreamingResponse:
    async def event_stream():
        try:
            async for event in gen:
                yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
        except Exception as exc:  # noqa: BLE001
            payload = {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        yield "data: {\"type\": \"end\"}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def one_shot(text: str) -> AsyncIterator[dict]:
    yield {"type": "token", "text": text}
    yield {"type": "done"}
