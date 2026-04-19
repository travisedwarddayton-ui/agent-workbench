"""webui-gatekeeper: fronts the OpenClaw gateway's /v1/chat/completions endpoint.

Intercepts Open WebUI's background meta-tasks (tag generation, follow-up suggestions,
query synthesis, emoji picks) and short-circuits them with tiny canned responses so
OpenClaw's full agent stack doesn't burn cycles on UI housekeeping. All real user
turns pass through unchanged.

Runs on container port 18790; host port 18800 → container 18790.
Open WebUI should be pointed at http://<host>:18800/v1
"""
from __future__ import annotations

import json
import os
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


UPSTREAM = os.getenv("UPSTREAM", "http://127.0.0.1:18789")
PORT = int(os.getenv("GATEKEEPER_PORT", "18790"))
HOST = os.getenv("GATEKEEPER_HOST", "0.0.0.0")


app = FastAPI(title="webui-gatekeeper")
client = httpx.AsyncClient(base_url=UPSTREAM, timeout=httpx.Timeout(600.0, connect=10.0))


def _is_meta_task(body: dict) -> tuple[bool, str]:
    """Detect Open WebUI meta-task prompts and return the canned reply shape."""
    msgs = body.get("messages") or []
    for m in msgs:
        if m.get("role") != "user":
            continue
        content = m.get("content") or ""
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str):
            continue
        low = content.lower()
        if "### task:" not in low:
            continue
        if "follow-up questions" in low or "follow_ups" in low:
            return True, '```json\n{"follow_ups": []}\n```'
        if "categorizing" in low and "tags" in low:
            return True, '```json\n{"tags": []}\n```'
        if "search queries" in low or "retrieval" in low:
            return True, '```json\n{"queries": []}\n```'
        if "emoji" in low:
            return True, "💬"
        if "title" in low and "concise" in low:
            return True, "New conversation"
        # Generic catch-all for unknown meta-tasks
        return True, "{}"
    return False, ""


def _canned_stream(body: dict, txt: str):
    now = int(time.time())
    cid = f"chatcmpl_wgk_{now}"
    model = body.get("model", "openclaw")
    frame1 = {
        "id": cid, "object": "chat.completion.chunk", "created": now, "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": txt}, "finish_reason": None}],
    }
    frame2 = {
        "id": cid, "object": "chat.completion.chunk", "created": now, "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    async def gen():
        yield f"data: {json.dumps(frame1)}\n\n"
        yield f"data: {json.dumps(frame2)}\n\n"
        yield "data: [DONE]\n\n"
    return gen()


def _canned_json(body: dict, txt: str) -> dict:
    now = int(time.time())
    return {
        "id": f"chatcmpl_wgk_{now}", "object": "chat.completion", "created": now,
        "model": body.get("model", "openclaw"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": txt}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    body = await req.json()
    is_meta, canned = _is_meta_task(body)
    if is_meta:
        if body.get("stream"):
            return StreamingResponse(_canned_stream(body, canned), media_type="text/event-stream")
        return JSONResponse(_canned_json(body, canned))

    # Real user turn — forward to OpenClaw transparently
    headers = {k: v for k, v in req.headers.items() if k.lower() not in ("host", "content-length")}
    if body.get("stream"):
        async def proxy_stream():
            async with client.stream("POST", "/v1/chat/completions", json=body, headers=headers) as r:
                async for chunk in r.aiter_bytes():
                    yield chunk
        return StreamingResponse(proxy_stream(), media_type="text/event-stream")
    r = await client.post("/v1/chat/completions", json=body, headers=headers)
    if r.headers.get("content-type", "").startswith("application/json"):
        return JSONResponse(r.json(), status_code=r.status_code)
    return Response(content=r.content, status_code=r.status_code,
                    headers={"content-type": r.headers.get("content-type", "application/octet-stream")})


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def passthrough(path: str, req: Request):
    body = await req.body()
    headers = {k: v for k, v in req.headers.items() if k.lower() not in ("host", "content-length")}
    r = await client.request(req.method, f"/{path}", content=body, headers=headers, params=req.query_params)
    resp_headers = {k: v for k, v in r.headers.items() if k.lower() not in ("content-encoding", "transfer-encoding", "content-length")}
    return Response(content=r.content, status_code=r.status_code, headers=resp_headers)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, log_level="info", access_log=True)
