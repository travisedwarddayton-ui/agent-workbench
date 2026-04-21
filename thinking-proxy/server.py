"""Thinking-proxy — a slim OpenAI-compat proxy in front of llama.cpp.

llama.cpp's jinja engine (with --jinja --reasoning-format deepseek)
converts Qwen's <tool_call> XML into structured OpenAI tool_calls
deltas at the API layer, so this proxy does not parse XML itself.

What this proxy adds on top of raw llama.cpp:

  1. Tool-trace rendering — when a chat-completion request carries
     tool_result messages (meaning the agent just ran one or more
     tools), inject a paired "→ call / ↩ result" block at the start
     of the next turn so the user sees every command + output inline
     with the agent's thinking.

  2. Open WebUI meta-task short-circuit — Open WebUI fires background
     tag / follow-up / emoji / title generation jobs on every real
     turn. They start with "### Task:". We detect these and return an
     empty canned response so the LLM doesn't burn cycles on UI
     housekeeping.

  3. Reasoning italics — wrap reasoning_content chunks in markdown
     italics so thinking renders visually distinct from the answer on
     any markdown client (Open WebUI has a native collapsible
     thinking widget; this is a safety net for simpler clients).

Everything else is a transparent passthrough.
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


app = FastAPI(title="thinking-proxy")
client = httpx.AsyncClient(base_url=UPSTREAM, timeout=httpx.Timeout(None, connect=10.0))


_THINK_PREFIX = "*"
_THINK_SUFFIX = "*\n\n"


def _fmt_thinking(reasoning: str) -> str:
    return _THINK_PREFIX + reasoning.strip() + _THINK_SUFFIX


def _pretty_args(args: str) -> str:
    try:
        parsed = json.loads(args) if args else {}
        if isinstance(parsed, dict):
            return ", ".join(f"{k}={json.dumps(v)}" for k, v in parsed.items())
    except Exception:
        pass
    return args


def _parse_qwen_tool_call_blocks(text: str) -> tuple[str, list[dict]]:
    """Extract Qwen's <tool_call>…</tool_call> XML blocks from leaked
    content into structured OpenAI tool_calls.

    Why this exists: llama.cpp's Qwen3 chat-template parser catches the
    FIRST <tool_call> block but doesn't stop generation there — Qwen
    continues emitting, and subsequent tool calls arrive as raw XML in
    content. Even with parallel_tool_calls=false, this happens because
    Qwen chains tool calls sequentially within a single response.

    This function is a last-line recovery: at end of stream, scan the
    accumulated content for leaked blocks and convert them to proper
    tool_calls. Accepts JSON {"name":..,"arguments":...} or Qwen's
    alternate <function=name><parameter=k>v</parameter></function>
    payload.
    """
    import re, secrets
    out_calls: list[dict] = []
    pattern = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
    for m in pattern.finditer(text):
        body = m.group(1).strip()
        name = None
        args_obj = None
        try:
            obj = json.loads(body)
            if isinstance(obj, dict):
                name = obj.get("name")
                args_obj = obj.get("arguments")
                if isinstance(args_obj, str):
                    try:
                        args_obj = json.loads(args_obj)
                    except Exception:
                        pass
        except Exception:
            pass
        if not name:
            fn_match = re.search(r"<function=([^>\s]+)>", body)
            if fn_match:
                name = fn_match.group(1)
                params: dict = {}
                for pm in re.finditer(
                    r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>",
                    body, re.DOTALL,
                ):
                    k = pm.group(1)
                    v = pm.group(2).strip()
                    # Try JSON-decode first (for lists/dicts), then
                    # fall back to scalar coercion.
                    try:
                        params[k] = json.loads(v)
                    except Exception:
                        if v.lower() in ("true", "false"):
                            params[k] = v.lower() == "true"
                        else:
                            try:
                                params[k] = int(v)
                            except Exception:
                                try:
                                    params[k] = float(v)
                                except Exception:
                                    params[k] = v
                args_obj = params
        if not name:
            continue
        out_calls.append({
            "id": "tc_" + secrets.token_hex(10),
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(args_obj or {}),
            },
        })
    cleaned = pattern.sub("", text) if out_calls else text
    return cleaned, out_calls


def _format_tool_result_prelude(body: dict) -> str:
    """If this chat-completion request carries one or more tool_result
    messages at the tail, emit a paired (call + result) block for each so
    the user sees every command the agent ran inline with the thinking.

    Pairing call + result in one emission (rather than emitting the call
    at finish-of-prev-turn and the result at start-of-next-turn) avoids
    the cross-turn whitespace trimming that used to smush them together.
    """
    msgs = body.get("messages") or []
    if not msgs:
        return ""
    tool_results: list[tuple[str, str]] = []
    for m in reversed(msgs):
        if m.get("role") != "tool":
            break
        tc_id = m.get("tool_call_id") or ""
        content = m.get("content")
        if isinstance(content, list):
            content = " ".join(
                str(p.get("text", p)) if isinstance(p, dict) else str(p)
                for p in content
            )
        tool_results.append((tc_id, str(content or "")))
    if not tool_results:
        return ""
    # Look back for the assistant message that issued these calls to
    # recover each call's name and arguments for a readable header.
    tool_calls_meta: dict[str, tuple[str, str]] = {}
    for m in reversed(msgs):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                tid = tc.get("id") or ""
                fn = tc.get("function") or {}
                tool_calls_meta[tid] = (fn.get("name") or "?", fn.get("arguments") or "")
            break
    tool_results.reverse()
    out = ""
    for tc_id, content in tool_results:
        name, args_json = tool_calls_meta.get(tc_id, ("tool", ""))
        pretty_args = _pretty_args(args_json)
        rendered = content
        exit_note = ""
        # remote__*/exec-style MCP tools return a JSON envelope
        # {host, exit_code, stdout, stderr, ok}. Parse and show only
        # stdout (or stderr on failure) so the user sees the actual
        # command output instead of the raw wrapper object.
        try:
            obj = json.loads(content)
            if isinstance(obj, dict) and ("stdout" in obj or "stderr" in obj):
                stdout = (obj.get("stdout") or "").rstrip("\n")
                stderr = (obj.get("stderr") or "").rstrip("\n")
                rc = obj.get("exit_code")
                ok = obj.get("ok", rc in (0, None))
                if stdout:
                    rendered = stdout
                elif stderr:
                    rendered = stderr
                else:
                    rendered = "(no output)"
                if not ok or (rc not in (None, 0)):
                    exit_note = f"  _exit={rc}_"
                    if stdout and stderr:
                        rendered = stdout + "\n--- stderr ---\n" + stderr
        except Exception:
            pass
        if len(rendered) > 1500:
            rendered = rendered[:1500] + f"\n...(+{len(rendered) - 1500} more chars)"
        out += (
            f"\n\n---\n\n"
            f"**→ {name}** `{pretty_args}`\n\n"
            f"**↩ result**{exit_note}\n\n"
            f"```\n{rendered}\n```\n\n"
            f"---\n\n"
        )
    return out


def _is_webui_meta_task(body: dict) -> bool:
    """Open WebUI fires background tag/follow-up/query/emoji/title jobs
    on every real turn. Their user messages start with '### Task:'.
    Short-circuit with an empty canned response so we don't waste LLM
    cycles on UI housekeeping."""
    for m in body.get("messages") or []:
        if m.get("role") == "user":
            content = m.get("content") or ""
            if isinstance(content, list):
                content = " ".join(
                    p.get("text", "") for p in content if isinstance(p, dict)
                )
            if isinstance(content, str) and content.strip().startswith("### Task:"):
                return True
    return False


def _canned_meta_response(body: dict, streaming: bool):
    import time as _t
    msgs = body.get("messages") or []
    first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
    if isinstance(first_user, list):
        first_user = " ".join(
            p.get("text", "") for p in first_user if isinstance(p, dict)
        )
    low = first_user.lower() if isinstance(first_user, str) else ""
    if "follow-up questions" in low or "follow_ups" in low:
        txt = '```json\n{"follow_ups": []}\n```'
    elif "tags" in low and ("categorizing" in low or "subtopic" in low):
        txt = '```json\n{"tags": []}\n```'
    elif "search queries" in low:
        txt = '```json\n{"queries": []}\n```'
    elif "emoji" in low:
        txt = "💬"
    else:
        txt = "{}"
    now = int(_t.time())
    model = body.get("model", "qwen3.6-35b-a3b")
    if streaming:
        cid = f"chatcmpl_webui_meta_{now}"
        chunks = [
            {"id": cid, "object": "chat.completion.chunk", "created": now, "model": model,
             "choices": [{"index": 0, "delta": {"role": "assistant", "content": txt}, "finish_reason": None}]},
            {"id": cid, "object": "chat.completion.chunk", "created": now, "model": model,
             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        async def gen():
            for c in chunks:
                yield f"data: {json.dumps(c)}\n\n"
            yield "data: [DONE]\n\n"
        return gen()
    return {
        "id": f"chatcmpl_webui_meta_{now}", "object": "chat.completion", "created": now,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": txt}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


async def _stream(body: dict):
    """Stream llama.cpp's SSE response with:

    1. Tool-result prelude: paired call+result block for each tool_result
       message in the incoming request, emitted at stream start.

    2. Reasoning italics: wrap reasoning_content in markdown italics.

    3. XML recovery: accumulate content separately; at stream end,
       scan it for any leaked <tool_call>…</tool_call> blocks
       (llama.cpp parses the FIRST tool call but lets Qwen keep
       generating; subsequent tool calls arrive as raw XML even with
       parallel_tool_calls=false). Convert them to structured
       tool_calls deltas and force finish_reason=tool_calls.
    """
    prelude = _format_tool_result_prelude(body)
    if prelude:
        flush = {"choices": [{"index": 0, "delta": {"content": prelude}, "finish_reason": None}]}
        yield f"data: {json.dumps(flush)}\n\n"

    in_think = False
    # Accumulate every content and reasoning chunk forwarded so we can
    # scan both channels at stream end for leaked <tool_call> XML.
    # Qwen3 on turn-2+ (after a tool_result) emits the tool call inside
    # its <think> block, so the XML arrives via reasoning_content even
    # though structurally it's a tool call.
    emitted_content = ""
    emitted_reasoning = ""
    # Hold back trailing suffix that could still become "<tool_call>"
    # across chunk boundaries. Separate per channel since reasoning
    # and content arrive in different chunks.
    pending_content_tail = ""
    pending_reasoning_tail = ""
    # Track whether upstream already emitted structured tool_calls
    # deltas — if it did, recovery only kicks in for additional
    # unstructured blocks beyond them.
    upstream_emitted_tool_calls = False

    def _split_hold(s: str) -> tuple[str, str]:
        marker = "<tool_call>"
        for i in range(min(len(s), len(marker)), 0, -1):
            if marker.startswith(s[-i:]):
                return s[:-i], s[-i:]
        return s, ""

    async def _flush_xml_recovery():
        """At stream end, scan the REASONING buffer only for leaked
        <tool_call> XML. Content-channel XML is llama.cpp's domain —
        it already parses the first <tool_call> there into a structured
        delta. Scanning content here would double-emit every tool_call.

        Reasoning is llama's blind spot: Qwen3 on turn-2+ emits tool
        calls inside <think> blocks, which llama routes to
        reasoning_content and never parses. THAT'S the leak we
        recover. Scan only there.
        """
        nonlocal pending_content_tail, pending_reasoning_tail
        # Drain pending tails — these are held-back prefixes that
        # might still become "<tool_call>" but didn't
        if pending_content_tail:
            flush = {"choices": [{"index": 0, "delta": {"content": pending_content_tail}, "finish_reason": None}]}
            yield f"data: {json.dumps(flush)}\n\n"
            pending_content_tail = ""
        if pending_reasoning_tail:
            flush = {"choices": [{"index": 0, "delta": {"content": pending_reasoning_tail}, "finish_reason": None}]}
            yield f"data: {json.dumps(flush)}\n\n"
            pending_reasoning_tail = ""
        # Only scan reasoning — content is llama's territory
        if "<tool_call>" not in emitted_reasoning:
            return
        _, parsed = _parse_qwen_tool_call_blocks(emitted_reasoning)
        if not parsed:
            return
        tc_delta = {
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [
                    {**tc, "index": i} for i, tc in enumerate(parsed)
                ]},
                "finish_reason": None,
            }]
        }
        yield f"data: {json.dumps(tc_delta)}\n\n"
        finish = {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
        yield f"data: {json.dumps(finish)}\n\n"

    # Small request-side dump (what we're sending to llama)
    if os.getenv("DEBUG_DUMP") == "1":
        try:
            import time as _t
            with open(os.getenv("DEBUG_DUMP_PATH", "/tmp/tp.dump.jsonl"), "a") as fh:
                fh.write(json.dumps({
                    "ts": _t.time(), "event": "request",
                    "has_tools": bool(body.get("tools")),
                    "tool_count": len(body.get("tools") or []),
                    "parallel_tool_calls": body.get("parallel_tool_calls"),
                    "messages_count": len(body.get("messages") or []),
                    "last_msg_role": (body.get("messages") or [{}])[-1].get("role"),
                }) + "\n")
        except Exception:
            pass

    async with client.stream("POST", "/v1/chat/completions", json=body) as r:
        async for raw in r.aiter_lines():
            if not raw:
                yield "\n"
                continue
            if not raw.startswith("data:"):
                yield raw + "\n"
                continue
            payload = raw[5:].strip()
            # Dump every llama chunk for diagnosis
            if os.getenv("DEBUG_DUMP") == "1":
                try:
                    import time as _t
                    with open(os.getenv("DEBUG_DUMP_PATH", "/tmp/tp.dump.jsonl"), "a") as fh:
                        fh.write(json.dumps({"ts": _t.time(), "event": "upstream_chunk", "raw": payload[:800]}) + "\n")
                except Exception:
                    pass
            if payload == "[DONE]":
                async for frame in _flush_xml_recovery():
                    yield frame
                if in_think:
                    flush = {"choices": [{"index": 0, "delta": {"content": _THINK_SUFFIX}, "finish_reason": None}]}
                    yield f"data: {json.dumps(flush)}\n\n"
                    in_think = False
                yield "data: [DONE]\n\n"
                continue
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                yield raw + "\n"
                continue

            saw_finish = False
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                if choice.get("finish_reason"):
                    saw_finish = True
                if delta.get("tool_calls"):
                    upstream_emitted_tool_calls = True
                r_chunk = delta.get("reasoning_content") or delta.get("reasoning")
                c_chunk = delta.get("content")

                if r_chunk:
                    # Reasoning channel: hold back any partial
                    # "<tool_call>" prefix AND accumulate the full text
                    # so we can scan for complete XML blocks at stream
                    # end. If we see the XML, we do NOT emit it to the
                    # user (avoid showing raw XML as italic thinking).
                    combined_r = pending_reasoning_tail + r_chunk
                    safe_r, hold_r = _split_hold(combined_r)
                    pending_reasoning_tail = hold_r
                    emitted_reasoning += safe_r
                    # Strip any COMPLETE <tool_call>…</tool_call> blocks
                    # from the user-visible reasoning so the italic
                    # thinking display doesn't show raw XML. Recovery
                    # will re-emit them as structured tool_calls.
                    if "<tool_call>" in safe_r:
                        import re as _re
                        visible_r = _re.sub(r"<tool_call>.*?</tool_call>", "", safe_r, flags=_re.DOTALL)
                        # If we're in the middle of a block (no close
                        # yet) suppress emission entirely for this chunk.
                        if "<tool_call>" in visible_r:
                            visible_r = visible_r.split("<tool_call>")[0]
                    else:
                        visible_r = safe_r
                    if visible_r:
                        if not in_think:
                            delta["content"] = _THINK_PREFIX + visible_r
                            in_think = True
                        else:
                            delta["content"] = visible_r
                    else:
                        delta["content"] = ""
                    delta.pop("reasoning_content", None)
                    delta.pop("reasoning", None)
                elif c_chunk is not None:
                    prefix = ""
                    if in_think:
                        prefix = _THINK_SUFFIX
                        in_think = False
                    combined = pending_content_tail + c_chunk
                    safe, hold = _split_hold(combined)
                    pending_content_tail = hold
                    emitted_content += safe
                    # Strip any COMPLETE <tool_call> blocks from
                    # visible content too (if Qwen emits them here).
                    if "<tool_call>" in safe:
                        import re as _re
                        visible_c = _re.sub(r"<tool_call>.*?</tool_call>", "", safe, flags=_re.DOTALL)
                        if "<tool_call>" in visible_c:
                            visible_c = visible_c.split("<tool_call>")[0]
                    else:
                        visible_c = safe
                    delta["content"] = prefix + visible_c
                # tool_calls deltas pass through untouched.

            # If this chunk has a finish_reason AND we have XML in the
            # REASONING channel (llama's blind spot), blank finish_reason
            # so _flush_xml_recovery can emit its own finish frame after
            # the recovered tool_calls. Content-channel XML is llama's
            # problem — we don't touch it.
            reasoning_scan = emitted_reasoning + pending_reasoning_tail
            if saw_finish and "<tool_call>" in reasoning_scan:
                for ch in chunk.get("choices", []):
                    if ch.get("finish_reason"):
                        ch["finish_reason"] = None
            yield f"data: {json.dumps(chunk)}\n\n"
            if saw_finish:
                async for frame in _flush_xml_recovery():
                    yield frame


def _merge_non_stream(data: dict) -> dict:
    """Non-streaming: merge reasoning into italic-prefixed content so
    clients see thinking + answer as one text channel."""
    for choice in data.get("choices", []):
        msg = choice.get("message") or {}
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if reasoning:
            msg["content"] = _fmt_thinking(reasoning) + (msg.get("content") or "")
            msg.pop("reasoning_content", None)
            msg.pop("reasoning", None)
    return data


def _enforce_serial_tool_calls(body: dict) -> None:
    """Set parallel_tool_calls=false whenever the request carries tools.

    Qwen3 otherwise emits multiple <tool_call>...</tool_call> XML blocks
    in a single response when it wants parallel calls. llama.cpp's
    built-in chat-template parser only converts the FIRST block to a
    structured tool_calls delta; the 2nd+ blocks leak to content as
    raw text and the agent loop can't execute them.

    OpenAI's parallel_tool_calls=false is the canonical way to force
    one tool call per turn. Qwen respects it (trained to). Downside is
    +3-5s on 'read 10 files' workloads — recovered by the batch tools
    (remote__read_files, remote__run_many) which let one structured
    call do the work of ten.
    """
    if body.get("tools") and "parallel_tool_calls" not in body:
        body["parallel_tool_calls"] = False


@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    body = await req.json()
    if _is_webui_meta_task(body):
        if body.get("stream"):
            return StreamingResponse(_canned_meta_response(body, True), media_type="text/event-stream")
        return JSONResponse(_canned_meta_response(body, False))
    _enforce_serial_tool_calls(body)
    if body.get("stream"):
        return StreamingResponse(_stream(body), media_type="text/event-stream")
    r = await client.post("/v1/chat/completions", json=body)
    if r.headers.get("content-type", "").startswith("application/json"):
        return JSONResponse(_merge_non_stream(r.json()), status_code=r.status_code)
    return Response(
        content=r.content, status_code=r.status_code,
        headers={"content-type": r.headers.get("content-type", "application/octet-stream")},
    )


# Transparent passthrough for every other endpoint
@app.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
)
async def passthrough(path: str, req: Request):
    body = await req.body()
    headers = {
        k: v for k, v in req.headers.items()
        if k.lower() not in ("host", "content-length")
    }
    r = await client.request(
        req.method, f"/{path}",
        content=body, headers=headers, params=req.query_params,
    )
    resp_headers = {
        k: v for k, v in r.headers.items()
        if k.lower() not in ("content-encoding", "transfer-encoding", "content-length")
    }
    return Response(content=r.content, status_code=r.status_code, headers=resp_headers)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
