"""Watches OpenClaw session JSONL files and auto-indexes every user/assistant
message into FalkorDB (graph) + DuckDB (ledger) via the mem-mcp `remember` tool.

Implements Option A of the capture design: explicit `remember()` calls stay
for curated decisions; this sidecar captures the full turn-by-turn chatter
tagged `auto=true` so you can filter later.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from fastmcp import Client


SESSIONS_ROOT = Path(os.getenv(
    "SESSIONS_ROOT",
    "/home/workbench/.openclaw/.openclaw/agents",
))
STATE_FILE = Path(os.getenv(
    "TAILER_STATE_FILE",
    "/home/workbench/.openclaw/.tailer_state.json",
))
MCP_URL = os.getenv("MEM_MCP_URL", "http://127.0.0.1:8765/sse")
POLL_SECONDS = float(os.getenv("TAILER_POLL_SECONDS", "2"))

# Files the tailer overwrites with a live 'where did we leave off?' digest.
# These are the surfaces users/editors open and expect to see a recap.
DIGEST_TARGETS = [
    Path("/workspace/memory.md"),
    Path("/workspace/claude-mini/memory.md"),
]
# Refresh the digest file on these signals (event-driven, not timer-driven):
#   - whenever at least one new :Chat was indexed in this poll
#   - first boot (so the file is present even before any chat activity)
# FalkorDB remains the source of truth; the file is a rendered view kept fresh by events.
# A conservative upper bound (FALLBACK_EVERY polls) still regenerates if the graph
# changed via another client (e.g. direct Cypher writes bypassing the tailer).
FALLBACK_EVERY = int(os.getenv("TAILER_DIGEST_FALLBACK_EVERY", "60"))  # 60*2s = 2 min


def log(msg: str) -> None:
    print(f"[tailer] {msg}", flush=True)


def load_state() -> dict[str, int]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            return {}
    return {}


def save_state(state: dict[str, int]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE_FILE)


def extract_text(ev: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return (role, joined_text) for a `type: message` event, else (None, None)."""
    msg = ev.get("message") or {}
    role = msg.get("role")
    if role not in ("user", "assistant"):
        return None, None
    content = msg.get("content") or []
    parts: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            t = part.get("text")
            if isinstance(t, str) and t.strip():
                parts.append(t.strip())
    if not parts:
        return role, None
    return role, "\n\n".join(parts)


def iter_session_files() -> list[Path]:
    out: list[Path] = []
    if not SESSIONS_ROOT.exists():
        return out
    for agent_dir in SESSIONS_ROOT.iterdir():
        sess_dir = agent_dir / "sessions"
        if sess_dir.is_dir():
            out.extend(sess_dir.glob("*.jsonl"))
    return sorted(out)


async def refresh_digest(client: Client) -> None:
    """Pull a session digest via mem-mcp and write its markdown to every DIGEST_TARGET."""
    try:
        r = await client.call_tool("sessions_digest", {"limit": 10})
        md = None
        if r.data and isinstance(r.data, dict):
            md = r.data.get("markdown")
        if md is None and r.content:
            # Fallback: parse JSON from text block
            try:
                payload = json.loads(r.content[0].text)
                md = payload.get("markdown")
            except Exception:
                md = None
        if not md:
            return
        for target in DIGEST_TARGETS:
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(target.suffix + ".tmp")
                tmp.write_text(md)
                tmp.replace(target)
            except Exception as e:
                log(f"digest write failed ({target}): {e}")
    except Exception as e:
        log(f"digest refresh failed: {e}")


async def tail() -> None:
    state = load_state()
    log(f"watching {SESSIONS_ROOT} → indexing into {MCP_URL}")

    # Durable connection to mem-mcp
    async with Client(MCP_URL) as client:
        tick = 0
        total_indexed = 0
        await refresh_digest(client)  # ensure file exists at boot
        while True:
            tick += 1
            indexed_this_tick = 0
            for f in iter_session_files():
                session_id = f.stem  # UUID
                agent_id = f.parent.parent.name  # .../{agent}/sessions/{file}
                key = f"{agent_id}/{session_id}"
                offset = state.get(key, 0)

                try:
                    size = f.stat().st_size
                except FileNotFoundError:
                    continue
                if size <= offset:
                    continue

                indexed = 0
                try:
                    with f.open("rb") as fh:
                        fh.seek(offset)
                        for raw in fh:
                            line = raw.decode("utf-8", errors="replace").strip()
                            if line:
                                try:
                                    ev = json.loads(line)
                                except json.JSONDecodeError:
                                    continue
                                if ev.get("type") == "message":
                                    role, text = extract_text(ev)
                                    if text:
                                        try:
                                            await client.call_tool(
                                                "remember",
                                                {
                                                    "text": text,
                                                    "kind": "chat",
                                                    "tags": ["auto", role or "unknown", agent_id],
                                                    "session": session_id,
                                                },
                                            )
                                            indexed += 1
                                        except Exception as e:
                                            log(f"remember failed ({session_id[:8]}): {e}")
                                            # Stop at this line; retry next tick
                                            break
                            offset = fh.tell()
                except Exception as e:
                    log(f"error reading {f}: {e}")
                    continue

                state[key] = offset
                if indexed:
                    log(f"+{indexed} turns from session {session_id[:8]} (agent={agent_id})")
                    indexed_this_tick += indexed

            save_state(state)

            # Event-driven: refresh memory.md iff a new chat landed this tick.
            # Fallback: periodic regen in case another client touched the graph.
            if indexed_this_tick > 0 or tick % FALLBACK_EVERY == 0:
                await refresh_digest(client)
            total_indexed += indexed_this_tick

            await asyncio.sleep(POLL_SECONDS)


if __name__ == "__main__":
    try:
        asyncio.run(tail())
    except KeyboardInterrupt:
        sys.exit(0)
