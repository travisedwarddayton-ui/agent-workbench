"""Thinking-proxy: sits in front of llama-server's OpenAI-compatible API and
merges the model's reasoning_content stream into the content stream, wrapped
in <think>…</think> markers. Every client (OpenClaw, ClawCode, Jupyter, curl)
now sees the chain of thought inline without any client-side changes.

Transparent proxy for every other endpoint.
"""
from __future__ import annotations

import json
import os

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


UPSTREAM = os.getenv("UPSTREAM", "http://127.0.0.1:8082")
PORT = int(os.getenv("PROXY_PORT", "8080"))
HOST = os.getenv("PROXY_HOST", "0.0.0.0")

# Diagnostic: when DEBUG_DUMP=1, write every /v1/chat/completions request body
# and every upstream response chunk to a rolling file so we can audit whether
# tools:[...] schemas are being passed and whether Qwen emits tool_calls back.
DEBUG_DUMP = os.getenv("DEBUG_DUMP", "0") == "1"
DEBUG_DUMP_PATH = os.getenv("DEBUG_DUMP_PATH", "/var/log/workbench/thinking-proxy.dump.jsonl")


def _dump(event: str, payload):
    if not DEBUG_DUMP:
        return
    try:
        import time as _t
        rec = {"ts": _t.time(), "event": event, "payload": payload}
        with open(DEBUG_DUMP_PATH, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
    except Exception:
        pass


app = FastAPI(title="thinking-proxy")
client = httpx.AsyncClient(base_url=UPSTREAM, timeout=httpx.Timeout(None, connect=10.0))


# No prefix/suffix markers that downstream parsers (OpenClaw) treat as section
# delimiters. Thinking streams as italic, blockquote-free text; answer follows
# naturally on the next paragraph.
_THINK_PREFIX = "*"        # mark thinking as italics
_THINK_SUFFIX = "*\n\n"    # close italics + paragraph break before answer


def _fmt_thinking(reasoning: str) -> str:
    """Render the reasoning as a markdown section so it's visually distinct
    in any markdown-rendering UI (Control UI, ClawCode, Jupyter, etc.)."""
    return _THINK_PREFIX + reasoning.strip() + _THINK_SUFFIX


def _merge_non_stream(data: dict) -> dict:
    """Merge reasoning into the content field and strip the separate
    reasoning_content field — downstream clients (OpenClaw, Open WebUI)
    get a single clean text channel with our markdown rendering.
    """
    for choice in data.get("choices", []):
        msg = choice.get("message") or {}
        reasoning = msg.get("reasoning_content") or ""
        if reasoning:
            original = msg.get("content") or ""
            msg["content"] = _fmt_thinking(reasoning) + original
            msg.pop("reasoning_content", None)
    return data


async def _stream(body: dict):
    """Proxy the SSE stream, translating reasoning_content deltas into content
    deltas, and buffering small chunks until a natural boundary so the UI
    receives whole phrases/sentences rather than one-token-per-flush. Many
    chat UIs render each received delta as a separate visual block, which is
    why unbuffered streams appear as 'one word per line'."""
    in_think = False
    buf = ""          # reasoning/thinking buffer
    content_buf = ""  # answer buffer (same logic, separate state so think/answer transition is clean)
    # Real sentence boundaries only — spaces used to cause per-word flushes,
    # which Open WebUI renders as one word per visible line.
    BOUNDARY_CHARS = (".", "!", "?", "\n", ":", ";", ")", "]", "}")
    MAX_BUF = 200     # force-flush at ~1 sentence-length

    async with client.stream("POST", "/v1/chat/completions", json=body) as r:
        async for raw in r.aiter_lines():
            if not raw:
                yield "\n"
                continue
            if not raw.startswith("data:"):
                yield raw + "\n"
                continue
            payload = raw[5:].strip()
            if payload == "[DONE]":
                # Flush any remaining buffered text BEFORE [DONE] so nothing is lost
                final_text = ""
                if buf:
                    final_text += buf
                    buf = ""
                if in_think:
                    final_text += _THINK_SUFFIX
                    in_think = False
                if content_buf:
                    final_text += content_buf
                    content_buf = ""
                if final_text:
                    flush = {"choices": [{"index": 0, "delta": {"content": final_text}, "finish_reason": None}]}
                    yield f"data: {json.dumps(flush)}\n\n"
                yield "data: [DONE]\n\n"
                continue
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                yield raw + "\n"
                continue

            emit_this_chunk = False
            has_finish = False
            for choice in chunk.get("choices", []):
                delta = choice.get("delta")
                if not delta:
                    continue
                if choice.get("finish_reason"):
                    has_finish = True
                r_chunk = delta.get("reasoning_content")
                c_chunk = delta.get("content")
                tool_calls_chunk = delta.get("tool_calls")

                # Tool-call deltas MUST pass through untouched. Drain any
                # buffered reasoning/content first so the UI sees the think
                # block end cleanly before the tool call, then emit this
                # frame as-is with tool_calls preserved.
                if tool_calls_chunk:
                    drain = ""
                    if buf:
                        drain += buf
                        buf = ""
                    if in_think:
                        drain += _THINK_SUFFIX
                        in_think = False
                    if content_buf:
                        drain += content_buf
                        content_buf = ""
                    if drain:
                        flush = {"choices": [{"index": 0, "delta": {"content": drain}, "finish_reason": None}]}
                        yield f"data: {json.dumps(flush)}\n\n"
                    # Strip reasoning_content from this frame but keep tool_calls
                    delta.pop("reasoning_content", None)
                    emit_this_chunk = True
                    continue

                if r_chunk:
                    # Thinking tokens → accumulate with prefix on first one
                    if not in_think:
                        buf = _THINK_PREFIX + r_chunk
                        in_think = True
                    else:
                        buf += r_chunk
                    # Strip reasoning_content so downstream (OpenClaw) doesn't
                    # try to parse it in parallel with our rewritten content.
                    delta.pop("reasoning_content", None)
                    if any(b in r_chunk for b in BOUNDARY_CHARS) or len(buf) >= MAX_BUF:
                        delta["content"] = buf
                        buf = ""
                        emit_this_chunk = True
                    else:
                        delta["content"] = ""

                elif c_chunk is not None:
                    # Answer tokens → also buffer so Open WebUI renders phrases, not words
                    to_emit = ""
                    if in_think:
                        # Transition: dump held thinking buf + suffix
                        to_emit = buf + _THINK_SUFFIX
                        buf = ""
                        in_think = False
                    content_buf += c_chunk
                    if any(b in c_chunk for b in BOUNDARY_CHARS) or len(content_buf) >= MAX_BUF:
                        to_emit += content_buf
                        content_buf = ""
                        emit_this_chunk = True
                        delta["content"] = to_emit
                    elif to_emit:
                        delta["content"] = to_emit
                        emit_this_chunk = True
                    else:
                        delta["content"] = ""

            # Skip frames that have no payload (buffering)
            if not emit_this_chunk and not has_finish:
                continue

            # Before the final frame, drain all buffers
            if has_finish:
                drain = ""
                if buf:
                    drain += buf
                    buf = ""
                if in_think:
                    drain += _THINK_SUFFIX
                    in_think = False
                if content_buf:
                    drain += content_buf
                    content_buf = ""
                if drain:
                    flush = {"choices": [{"index": 0, "delta": {"content": drain}, "finish_reason": None}]}
                    yield f"data: {json.dumps(flush)}\n\n"

            yield f"data: {json.dumps(chunk)}\n\n"


async def _stream_with_dump(body: dict):
    """Wraps _stream() so we can record whether upstream ever emits tool_calls
    in a delta. Only captures structure, not full token text."""
    saw_tool_calls = False
    saw_content = False
    saw_reasoning = False
    async for frame in _stream(body):
        if DEBUG_DUMP and frame.startswith("data:"):
            payload = frame[5:].strip()
            if payload and payload != "[DONE]":
                try:
                    obj = json.loads(payload)
                    for ch in obj.get("choices", []):
                        d = ch.get("delta") or {}
                        if d.get("tool_calls"):
                            saw_tool_calls = True
                            _dump("stream_tool_call_delta", d.get("tool_calls"))
                        if d.get("content"):
                            saw_content = True
                        if d.get("reasoning_content"):
                            saw_reasoning = True
                except Exception:
                    pass
        yield frame
    _dump("stream_summary", {
        "saw_tool_calls": saw_tool_calls,
        "saw_content": saw_content,
        "saw_reasoning": saw_reasoning,
    })


def _is_webui_meta_task(body: dict) -> bool:
    """Open WebUI fires background 'tag/follow-up/query' jobs on every real turn.
    Their user messages start with '### Task:'. Detecting these lets us short-circuit
    with an empty/minimal reply so the LLM doesn't burn cycles on UI housekeeping.
    """
    msgs = body.get("messages") or []
    for m in msgs:
        if m.get("role") == "user":
            content = m.get("content") or ""
            if isinstance(content, list):
                content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
            if isinstance(content, str) and content.strip().startswith("### Task:"):
                return True
    return False


def _canned_meta_response(body: dict, streaming: bool):
    """Return a minimal empty-structure reply Open WebUI's meta-task code accepts."""
    import time as _t
    # Look for patterns so we return the shape Open WebUI expects
    msgs = body.get("messages") or []
    first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
    if isinstance(first_user, list):
        first_user = " ".join(p.get("text", "") for p in first_user if isinstance(p, dict))
    txt = ""
    low = first_user.lower() if isinstance(first_user, str) else ""
    if "follow-up questions" in low or "follow_ups" in low:
        txt = '```json\n{"follow_ups": []}\n```'
    elif "tags" in low and ("categorizing" in low or "subtopic" in low):
        txt = '```json\n{"tags": []}\n```'
    elif "search queries" in low:
        txt = '```json\n{"queries": []}\n```'
    elif "emoji" in low:
        txt = '💬'
    else:
        txt = '{}'
    now = int(_t.time())
    if streaming:
        cid = f"chatcmpl_webui_meta_{now}"
        chunks = [
            {"id": cid, "object": "chat.completion.chunk", "created": now, "model": body.get("model", "qwen3.6-35b-a3b"),
             "choices": [{"index": 0, "delta": {"role": "assistant", "content": txt}, "finish_reason": None}]},
            {"id": cid, "object": "chat.completion.chunk", "created": now, "model": body.get("model", "qwen3.6-35b-a3b"),
             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        async def gen():
            for c in chunks:
                yield f"data: {json.dumps(c)}\n\n"
            yield "data: [DONE]\n\n"
        return gen()
    return {
        "id": f"chatcmpl_webui_meta_{now}", "object": "chat.completion", "created": now,
        "model": body.get("model", "qwen3.6-35b-a3b"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": txt}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    body = await req.json()
    # Short-circuit Open WebUI meta-tasks — don't waste LLM cycles on them.
    if _is_webui_meta_task(body):
        if body.get("stream"):
            return StreamingResponse(_canned_meta_response(body, True), media_type="text/event-stream")
        return JSONResponse(_canned_meta_response(body, False))
    # Diagnostic dump: show tool schema presence, message count, tool_choice
    _dump("request", {
        "has_tools": bool(body.get("tools")),
        "tool_count": len(body.get("tools") or []),
        "tool_names": [(t.get("function") or {}).get("name") for t in (body.get("tools") or [])],
        "tool_choice": body.get("tool_choice"),
        "model": body.get("model"),
        "stream": body.get("stream"),
        "message_count": len(body.get("messages") or []),
        "last_user_preview": (next((m.get("content") for m in reversed(body.get("messages") or []) if m.get("role") == "user"), "") or "")[:500] if isinstance(next((m.get("content") for m in reversed(body.get("messages") or []) if m.get("role") == "user"), ""), str) else "<non-str>",
        "full_body": body,
    })
    if body.get("stream"):
        return StreamingResponse(_stream_with_dump(body), media_type="text/event-stream")
    r = await client.post("/v1/chat/completions", json=body)
    if r.headers.get("content-type", "").startswith("application/json"):
        return JSONResponse(_merge_non_stream(r.json()), status_code=r.status_code)
    return Response(content=r.content, status_code=r.status_code,
                    headers={"content-type": r.headers.get("content-type", "application/octet-stream")})


# Transparent passthrough for every other endpoint (/v1/models, /health, /props, /slots, etc.)
@app.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
)
async def passthrough(path: str, req: Request):
    body = await req.body()
    headers = {k: v for k, v in req.headers.items() if k.lower() not in ("host", "content-length")}
    r = await client.request(
        req.method,
        f"/{path}",
        content=body,
        headers=headers,
        params=req.query_params,
    )
    resp_headers = {k: v for k, v in r.headers.items() if k.lower() not in ("content-encoding", "transfer-encoding", "content-length")}
    return Response(content=r.content, status_code=r.status_code, headers=resp_headers)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
