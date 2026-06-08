"""Workbench memory MCP — FalkorDB (graph) + DuckDB (ledger) + Jina v2.

Tool families:
  - workspace: create_workspace, list_workspaces
  - memory:    remember, recall, trace, sessions_digest
  - decision:  record_decision, record_pattern, record_antipattern
  - plan:      plan_create, plan_update_step, plan_next_step, plan_complete
  - reflect:   distill_session
  - scaffold:  scaffold_test_app
  - ledger:    ledger_record_event, ledger_session_summary,
               ledger_workspace_activity, ledger_query, ledger_sql_readonly
  - misc:      health
"""
from __future__ import annotations

import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import duckdb
from falkordb import FalkorDB
from fastmcp import FastMCP
from openai import OpenAI


# ── config ────────────────────────────────────────────────────────────────
FALKORDB_HOST = os.getenv("FALKORDB_HOST", "falkordb")
FALKORDB_PORT = int(os.getenv("FALKORDB_PORT", "6379"))
FALKORDB_GRAPH = os.getenv("FALKORDB_GRAPH", "workbench_memory")

DUCKDB_PATH = os.getenv("DUCKDB_PATH", "/var/lib/workbench/duckdb/ledger.db")

EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "http://127.0.0.1:8081/v1")
EMBED_MODEL = os.getenv("EMBED_MODEL", "jina-code-v2")

RERANK_BASE_URL = os.getenv("RERANK_BASE_URL", "http://127.0.0.1:8083")
RERANK_MODEL = os.getenv("RERANK_MODEL", "qwen3-reranker")

CHAT_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.6-35b-a3b")

MEM_MCP_HOST = os.getenv("MEM_MCP_HOST", "0.0.0.0")
MEM_MCP_PORT = int(os.getenv("MEM_MCP_PORT", "8765"))


# ── clients ───────────────────────────────────────────────────────────────
_db = FalkorDB(host=FALKORDB_HOST, port=FALKORDB_PORT)
_graph = _db.select_graph(FALKORDB_GRAPH)

embed_client = OpenAI(base_url=EMBED_BASE_URL, api_key="sk-local")
chat_client = OpenAI(base_url=CHAT_BASE_URL, api_key="sk-local-workbench")


# ── helpers ───────────────────────────────────────────────────────────────
def _now_ms() -> int:
    return int(time.time() * 1000)


def _uid() -> str:
    return str(uuid.uuid4())


def _embed(text: str) -> list[float]:
    # Jina Code v2's usable ctx is 2048 tokens. Tokens-per-char varies 2.5–4
    # across English/code/CJK — truncate preemptively, then halve on any
    # ctx-exceeded error so a single oversize chat can't block the tailer forever.
    if len(text) > 5500:
        text = text[:5500]
    try:
        r = embed_client.embeddings.create(model=EMBED_MODEL, input=text)
    except Exception:
        r = embed_client.embeddings.create(model=EMBED_MODEL, input=text[: len(text) // 2])
    return r.data[0].embedding


def _rerank(query: str, documents: list[str], top_n: int) -> list[dict[str, Any]] | None:
    """Cross-encoder rerank via Qwen3-Reranker. Returns list of {index, relevance_score}."""
    if not documents:
        return []
    try:
        import httpx
        r = httpx.post(
            f"{RERANK_BASE_URL}/v1/rerank",
            json={
                "model": RERANK_MODEL,
                "query": query,
                "documents": documents,
                "top_n": min(top_n, len(documents)),
            },
            timeout=30.0,
        )
        r.raise_for_status()
        return r.json().get("results", [])
    except Exception:
        return None


# ── FalkorDB query helpers ────────────────────────────────────────────────
def _cols(result) -> list[str]:
    """Normalize FalkorDB header across SDK versions to a list of column names."""
    hdr = getattr(result, "header", None) or []
    out: list[str] = []
    for h in hdr:
        if isinstance(h, (list, tuple)):
            out.append(h[1] if len(h) > 1 else str(h[0]))
        else:
            out.append(str(h))
    return out


def _dictify(result) -> list[dict[str, Any]]:
    rows = getattr(result, "result_set", None) or []
    if not rows:
        return []
    cols = _cols(result)
    return [dict(zip(cols, row)) for row in rows]


def _q(cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    return _dictify(_graph.query(cypher, params or {}))


def _qs(cypher: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
    rows = _q(cypher, params)
    return rows[0] if rows else None


def _ensure_workspace_node(workspace: str) -> None:
    """MERGE a :Workspace node. If new, seed its embedding from its id."""
    _q(
        """
        MERGE (w:Workspace {id: $id})
        ON CREATE SET
          w.name = $id,
          w.description = '',
          w.tech_stack = [],
          w.created_at = $ts,
          w.embedding = vecf32($emb)
        """,
        {"id": workspace, "ts": _now_ms(), "emb": _embed(workspace)},
    )


# ── DuckDB ledger ─────────────────────────────────────────────────────────
_ledger_lock = threading.Lock()
_ledger_conn: duckdb.DuckDBPyConnection | None = None


def _ledger_init() -> duckdb.DuckDBPyConnection:
    """Lazy-init DuckDB connection + schema. Thread-safe via module lock."""
    global _ledger_conn
    if _ledger_conn is not None:
        return _ledger_conn
    with _ledger_lock:
        if _ledger_conn is not None:
            return _ledger_conn
        os.makedirs(os.path.dirname(DUCKDB_PATH), exist_ok=True)
        conn = duckdb.connect(DUCKDB_PATH)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id         UUID      DEFAULT uuid(),
                ts         TIMESTAMP DEFAULT now(),
                workspace  VARCHAR,
                session_id VARCHAR,
                agent      VARCHAR,
                kind       VARCHAR,
                tool       VARCHAR,
                tokens_in  BIGINT,
                tokens_out BIGINT,
                latency_ms DOUBLE,
                payload    VARCHAR,
                PRIMARY KEY (id)
            );
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS ix_events_ts ON events(ts);")
        conn.execute("CREATE INDEX IF NOT EXISTS ix_events_session ON events(session_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS ix_events_workspace ON events(workspace);")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id         VARCHAR PRIMARY KEY,
                workspace  VARCHAR,
                agent      VARCHAR,
                started_at TIMESTAMP,
                ended_at   TIMESTAMP,
                status     VARCHAR
            );
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS decisions_audit (
                id         UUID PRIMARY KEY,
                ts         TIMESTAMP,
                workspace  VARCHAR,
                summary    VARCHAR,
                rationale  TEXT,
                supersedes UUID
            );
        """)
        _ledger_conn = conn
        return conn


def _ledger_record_event(**kw) -> None:
    """Internal helper — append an event row. Never raises into caller."""
    try:
        conn = _ledger_init()
        with _ledger_lock:
            conn.execute(
                """
                INSERT INTO events (workspace, session_id, agent, kind, tool,
                                    tokens_in, tokens_out, latency_ms, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    kw.get("workspace"),
                    kw.get("session_id"),
                    kw.get("agent"),
                    kw.get("kind"),
                    kw.get("tool"),
                    kw.get("tokens_in"),
                    kw.get("tokens_out"),
                    kw.get("latency_ms"),
                    kw.get("payload"),
                ),
            )
    except Exception:
        # Ledger is observability — never break a graph write over it.
        pass


# Named read-only queries the agent can pull by key. Each maps to a parameterized
# SELECT. Adding one here is a deliberate curation step.
_NAMED_QUERIES: dict[str, str] = {
    "recent_events": """
        SELECT ts, workspace, session_id, agent, kind, tool, tokens_in, tokens_out
        FROM events
        WHERE ($workspace IS NULL OR workspace = $workspace)
        ORDER BY ts DESC
        LIMIT $limit
    """,
    "events_by_kind": """
        SELECT kind, count(*) AS n,
               sum(coalesce(tokens_in, 0))  AS tokens_in,
               sum(coalesce(tokens_out, 0)) AS tokens_out
        FROM events
        WHERE ($workspace IS NULL OR workspace = $workspace)
          AND ts >= now() - INTERVAL ($days) DAY
        GROUP BY kind
        ORDER BY n DESC
    """,
    "top_tools": """
        SELECT tool, count(*) AS calls,
               avg(latency_ms) AS avg_latency_ms,
               max(latency_ms) AS max_latency_ms
        FROM events
        WHERE tool IS NOT NULL
          AND ($workspace IS NULL OR workspace = $workspace)
          AND ts >= now() - INTERVAL ($days) DAY
        GROUP BY tool
        ORDER BY calls DESC
        LIMIT $limit
    """,
    "token_usage_daily": """
        SELECT date_trunc('day', ts) AS day,
               sum(coalesce(tokens_in, 0))  AS tokens_in,
               sum(coalesce(tokens_out, 0)) AS tokens_out
        FROM events
        WHERE ($workspace IS NULL OR workspace = $workspace)
          AND ts >= now() - INTERVAL ($days) DAY
        GROUP BY day
        ORDER BY day DESC
    """,
    "session_events": """
        SELECT ts, agent, kind, tool, tokens_in, tokens_out, latency_ms
        FROM events
        WHERE session_id = $session_id
        ORDER BY ts ASC
        LIMIT $limit
    """,
    "recent_decisions": """
        SELECT ts, workspace, summary, id, supersedes
        FROM decisions_audit
        WHERE ($workspace IS NULL OR workspace = $workspace)
        ORDER BY ts DESC
        LIMIT $limit
    """,
}


# Read-only SQL gate: only allow SELECT / WITH, reject any mutating keyword.
_READONLY_HEAD = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
_FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|TRUNCATE|ATTACH|COPY|"
    r"LOAD|INSTALL|PRAGMA|CALL|EXPORT|IMPORT)\b",
    re.IGNORECASE,
)


# ── server ────────────────────────────────────────────────────────────────
mcp = FastMCP("workbench-memory")


# ═════════════════════════════════════════════════════════════════════════
# Workspace tools
# ═════════════════════════════════════════════════════════════════════════

@mcp.tool
def create_workspace(
    id: str,
    name: str,
    description: str = "",
    tech_stack: list[str] | None = None,
) -> dict[str, Any]:
    """Seed (or upsert) a :Workspace node. Workspaces are the root of the memory DAG.

    Args:
        id: Short kebab-case identifier (e.g. 'ops-dashboard').
        name: Human-readable name.
        description: One-paragraph context: what is this project?
        tech_stack: List of key techs (e.g. ['python', 'fastapi', 'postgres']).
    """
    emb = _embed(f"{name}. {description}. stack: {', '.join(tech_stack or [])}")
    ts = _now_ms()
    _q(
        """
        MERGE (w:Workspace {id: $id})
        ON CREATE SET w.created_at = $ts
        SET w.name = $name,
            w.description = $description,
            w.tech_stack = $tech_stack,
            w.embedding = vecf32($emb),
            w.updated_at = $ts
        """,
        {
            "id": id, "name": name, "description": description,
            "tech_stack": tech_stack or [], "emb": emb, "ts": ts,
        },
    )
    return {"id": id, "name": name, "dim": len(emb)}


@mcp.tool
def list_workspaces() -> list[dict[str, Any]]:
    """List all :Workspace nodes, most-recently-touched first."""
    return _q(
        """
        MATCH (w:Workspace)
        OPTIONAL MATCH (w)-[:CONTAINS]->(n)
        RETURN w.id AS id, w.name AS name, w.description AS description,
               w.tech_stack AS tech_stack, w.created_at AS created_at,
               coalesce(w.updated_at, w.created_at) AS updated_at,
               count(n) AS node_count
        ORDER BY updated_at DESC
        """
    )


# ═════════════════════════════════════════════════════════════════════════
# Core memory tools
# ═════════════════════════════════════════════════════════════════════════

@mcp.tool
def remember(
    text: str,
    kind: str = "chat",
    tags: list[str] | None = None,
    workspace: str = "unassigned",
    session: str | None = None,
) -> dict[str, Any]:
    """Create a :Chat or :Evidence node, vectorised and attached to its workspace.

    For structured knowledge use record_decision / record_pattern / record_antipattern instead.

    Args:
        text: Content to remember verbatim.
        kind: 'chat' (default) or 'evidence' (raw source material).
        tags: Optional topic tags for post-hoc filtering.
        workspace: Workspace id. Required for curated knowledge; 'unassigned' for drive-bys.
        session: Optional session id to group turns.
    """
    label = "Evidence" if kind == "evidence" else "Chat"
    emb = _embed(text)
    nid = _uid()
    ts = _now_ms()
    tags = tags or []

    _ensure_workspace_node(workspace)
    _q(
        f"""
        MATCH (w:Workspace {{id: $workspace}})
        CREATE (n:{label} {{
            id: $id, text: $text, created_at: $ts,
            workspace: $workspace, embedding: vecf32($emb),
            tags: $tags, session: $session
        }})
        MERGE (w)-[:CONTAINS]->(n)
        SET w.updated_at = $ts
        """,
        {
            "id": nid, "text": text, "ts": ts, "workspace": workspace,
            "emb": emb, "tags": tags, "session": session or "default",
        },
    )

    # Mirror into the DuckDB ledger for SQL-queryable history. Best-effort.
    _ledger_record_event(
        workspace=workspace,
        session_id=session,
        agent=(tags[2] if len(tags) > 2 else None),   # session_tailer passes [auto, role, agent]
        kind=kind,
        tool="memory__remember",
        payload=text[:2000],
    )
    return {"id": nid, "kind": kind, "label": label, "workspace": workspace, "dim": len(emb)}


@mcp.tool
def recall(
    query: str,
    k: int = 5,
    kind: str | None = None,
    workspace: str | None = None,
    rerank: bool = True,
) -> list[dict[str, Any]]:
    """Two-phase semantic search: vector recall (Jina) → cross-encoder rerank (Qwen3-Reranker).

    Phase 1: fetch 4×k candidates per label by cosine similarity (fast, recall-oriented).
    Phase 2: rerank with Qwen3-Reranker-0.6B scoring (query, candidate) jointly
             for precision. Returns top-k by rerank_score.

    Args:
        query: Natural-language question or topic.
        k: Max results.
        kind: Restrict to one of chat, decision, pattern, antipattern, evidence, task, workspace.
        workspace: Restrict to one workspace (None = all).
        rerank: If True (default), apply reranker second stage. Set False for latency-sensitive calls.
    """
    emb = _embed(query)
    label_by_kind = {
        "chat": "Chat",
        "decision": "Decision",
        "pattern": "Pattern",
        "antipattern": "Antipattern",
        "evidence": "Evidence",
        "task": "Task",
        "workspace": "Workspace",
    }
    labels = [label_by_kind[kind]] if kind in label_by_kind else list(label_by_kind.values())

    candidate_k = k * 4 if rerank else k * 3
    merged: list[dict[str, Any]] = []
    for label in labels:
        # Label must be inlined — FalkorDB's vector call takes a literal label,
        # not a parameter. All labels are drawn from the closed dict above.
        # Signature: db.idx.vector.queryNodes(label, property, k, query_vector)
        try:
            rows = _q(
                f"""
                CALL db.idx.vector.queryNodes('{label}', 'embedding', $k, vecf32($emb))
                YIELD node, score
                WITH node, score
                WHERE $workspace IS NULL
                   OR node.workspace = $workspace
                   OR (labels(node) = ['Workspace'] AND node.id = $workspace)
                RETURN node.id AS id,
                       coalesce(node.text, node.summary, node.name) AS text,
                       labels(node) AS labels,
                       coalesce(node.tags, []) AS tags,
                       coalesce(node.workspace, node.id) AS workspace,
                       coalesce(node.created_at, node.ts) AS created_at,
                       score
                """,
                {"k": candidate_k, "emb": emb, "workspace": workspace},
            )
            merged.extend(rows)
        except Exception:
            # A label with no vector index yet (e.g. fresh graph) — skip it.
            continue

    # Dedup by id, keep highest cosine score per node
    seen: dict[str, dict[str, Any]] = {}
    for m in merged:
        if m["id"] not in seen or m["score"] > seen[m["id"]]["score"]:
            seen[m["id"]] = m
    merged = list(seen.values())
    merged.sort(key=lambda x: x["score"], reverse=True)

    if not rerank or not merged:
        return merged[:k]

    top_candidates = merged[: k * 4]
    rerank_results = _rerank(query, [c["text"] or "" for c in top_candidates], top_n=k)

    if rerank_results is None:
        return merged[:k]

    reranked: list[dict[str, Any]] = []
    for res in rerank_results:
        idx = res.get("index")
        if idx is None or idx >= len(top_candidates):
            continue
        out = dict(top_candidates[idx])
        out["cosine_score"] = out.pop("score")
        out["rerank_score"] = res.get("relevance_score", 0.0)
        out["score"] = out["rerank_score"]
        reranked.append(out)

    return reranked[:k]


@mcp.tool
def sessions_digest(
    limit: int = 10,
    workspace: str | None = None,
) -> dict[str, Any]:
    """Return a digest of recent sessions — a 'where did we leave off?' view.

    Groups auto-captured :Chat nodes by session, computes last-activity time,
    turn count, last user message, and any linked decisions. Returns both
    structured items AND a markdown-formatted view suitable for a file.

    Args:
        limit: Max sessions.
        workspace: Restrict to one workspace. None = all.
    """
    rows = _q(
        """
        MATCH (c:Chat)
        WHERE c.session IS NOT NULL
          AND ($workspace IS NULL OR c.workspace = $workspace)
        WITH c.session AS session,
             coalesce(c.workspace, 'unassigned') AS workspace,
             collect(c) AS turns
        WITH session, workspace, turns,
             size(turns) AS turn_count,
             reduce(m = 0, c IN turns | CASE WHEN c.created_at > m THEN c.created_at ELSE m END) AS last_at,
             reduce(m = 9999999999999, c IN turns | CASE WHEN c.created_at < m THEN c.created_at ELSE m END) AS first_at
        ORDER BY last_at DESC
        LIMIT $limit
        RETURN session, workspace, turn_count, first_at, last_at,
               [t IN turns WHERE 'user' IN coalesce(t.tags, []) | t.text][0..1] AS first_user,
               [t IN turns WHERE 'user' IN coalesce(t.tags, []) | t.text][-1..] AS last_user,
               [t IN turns WHERE 'assistant' IN coalesce(t.tags, []) | t.text][-1..] AS last_assistant
        """,
        {"workspace": workspace, "limit": limit},
    )

    items: list[dict[str, Any]] = []
    for r in rows:
        sess = r["session"]
        # Decisions linked via DISTILLED_FROM
        d1 = _q(
            """
            MATCH (c:Chat {session: $sess})<-[:DISTILLED_FROM]-(d:Decision)
            RETURN d.summary AS summary, d.id AS id
            LIMIT 3
            """,
            {"sess": sess},
        )
        # Decisions recorded around the same time as the session's chats
        d2 = _q(
            """
            MATCH (c:Chat {session: $sess})
            WITH c ORDER BY c.created_at LIMIT 100
            MATCH (w:Workspace {id: coalesce(c.workspace, 'unassigned')})-[:CONTAINS]->(d:Decision)
            WHERE d.created_at >= c.created_at - 300000
              AND d.created_at <= c.created_at + 300000
            RETURN DISTINCT d.summary AS summary, d.id AS id
            LIMIT 3
            """,
            {"sess": sess},
        )
        dec_rows = {d["id"]: d for d in d1 + d2 if d.get("summary")}.values()
        decisions = [{"id": d["id"][:8], "summary": d["summary"][:120]} for d in dec_rows]

        items.append({
            "session": sess,
            "session_short": sess[:8],
            "workspace": r["workspace"],
            "turn_count": r["turn_count"],
            "first_at_iso": datetime.fromtimestamp(r["first_at"]/1000, tz=timezone.utc).isoformat(timespec="minutes"),
            "last_at_iso":  datetime.fromtimestamp(r["last_at"]/1000, tz=timezone.utc).isoformat(timespec="minutes"),
            "age_minutes": int((_now_ms() - r["last_at"]) / 60000),
            "first_user_message": (r["first_user"] or [""])[0][:240] if r["first_user"] else "",
            "last_user_message":  (r["last_user"] or [""])[0][:240] if r["last_user"] else "",
            "last_assistant":     (r["last_assistant"] or [""])[0][:240] if r["last_assistant"] else "",
            "recent_decisions": decisions,
        })

    md = ["# Recent sessions — where did we leave off?", ""]
    if not items:
        md.append("_No recent sessions indexed yet._")
    for i, it in enumerate(items, 1):
        md.append(f"## {i}. Session `{it['session_short']}…`  —  workspace `{it['workspace']}`")
        md.append(f"- **Last activity**: {it['last_at_iso']}  ({it['age_minutes']} min ago)  ·  **{it['turn_count']} turns**")
        if it["first_user_message"]:
            md.append(f"- **Started with**: _{it['first_user_message'][:160]}_")
        if it["last_user_message"] and it["last_user_message"] != it["first_user_message"]:
            md.append(f"- **Last you said**: _{it['last_user_message'][:200]}_")
        if it["last_assistant"]:
            la = it["last_assistant"].replace("\n", " ")[:200]
            md.append(f"- **Last agent reply**: _{la}_")
        if it["recent_decisions"]:
            md.append(f"- **Decisions around this session**:")
            for d in it["recent_decisions"]:
                md.append(f"  - `{d['id']}` — {d['summary']}")
        md.append("")
    md.append("---")
    md.append(f"_Regenerated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}_")

    return {"count": len(items), "items": items, "markdown": "\n".join(md)}


@mcp.tool
def trace(
    workspace: str,
    limit: int = 20,
    kind: str | None = None,
) -> list[dict[str, Any]]:
    """Recent nodes in a workspace, newest first (any embedded kind).

    Args:
        workspace: Workspace id.
        limit: Max items.
        kind: Restrict to one label (e.g. 'Decision') or None for all.
    """
    cap = kind[0].upper() + kind[1:].lower() if kind else None
    label_filter = "AND ANY(l IN labels(n) WHERE l = $kind)" if cap else ""
    return _q(
        f"""
        MATCH (w:Workspace {{id: $workspace}})-[:CONTAINS]->(n)
        WHERE coalesce(n.created_at, n.ts) IS NOT NULL
          {label_filter}
        RETURN n.id AS id,
               coalesce(n.text, n.summary, n.name) AS text,
               labels(n) AS labels,
               coalesce(n.tags, []) AS tags,
               coalesce(n.created_at, n.ts) AS created_at
        ORDER BY coalesce(n.created_at, n.ts) DESC
        LIMIT $limit
        """,
        {"workspace": workspace, "limit": limit, "kind": cap},
    )


# ═════════════════════════════════════════════════════════════════════════
# Decision / Pattern / Antipattern tools
# ═════════════════════════════════════════════════════════════════════════

@mcp.tool
def record_decision(
    summary: str,
    rationale: str,
    workspace: str,
    tags: list[str] | None = None,
    supersedes: str | None = None,
    applies_to: list[str] | None = None,
    thoughts: str | None = None,
    thoughts_summary: str | None = None,
    applies_to_projects: list[str] | None = None,
) -> dict[str, Any]:
    """Create a :Decision node, embedded on the deliberation chain (schema_v=2).

    Args:
        summary: One-sentence statement of the choice made.
        rationale: The 'why'. Multi-sentence OK.
        workspace: Project name (e.g. 'workbench', 'cao-agent-platform', 'common').
        tags: Topic tags.
        supersedes: Optional id of an older :Decision this replaces (adds [:SUPERSEDES]).
        applies_to: Optional list of :File ids this decision constrains.
        thoughts: Full deliberation chain — leading turns, reasoning_content,
            considered alternatives. When present, embedding is computed on
            this (richer signal for recall) instead of summary+rationale.
            Empty/missing → schema_v=1 backward-compatible behaviour.
        thoughts_summary: 2–3 sentence digest of `thoughts` for previews.
        applies_to_projects: Other workspace ids this decision also affects
            (cross-project relevance — e.g. a Python-version decision in
            'common' that applies_to_projects=['workbench','geotrader']).
    """
    nid = _uid()
    ts = _now_ms()

    # Embedding source: prefer thoughts (richer), fall back to summary+rationale.
    if thoughts and thoughts.strip():
        embedding_source = thoughts
        schema_v = 2
    else:
        embedding_source = f"{summary}\n\nRationale: {rationale}"
        schema_v = 1
    emb = _embed(embedding_source)
    full_text = f"{summary}\n\nRationale: {rationale}"

    _ensure_workspace_node(workspace)
    _q(
        """
        MATCH (w:Workspace {id: $workspace})
        CREATE (d:Decision {
            id: $id, summary: $summary, rationale: $rationale, text: $full,
            thoughts: $thoughts, thoughts_summary: $thoughts_summary,
            schema_v: $schema_v,
            created_at: $ts, workspace: $workspace,
            embedding: vecf32($emb), tags: $tags, status: 'active'
        })
        MERGE (w)-[:CONTAINS]->(d)
        SET w.updated_at = $ts
        """,
        {
            "id": nid, "summary": summary, "rationale": rationale, "full": full_text,
            "thoughts": thoughts or "", "thoughts_summary": thoughts_summary or "",
            "schema_v": schema_v,
            "ts": ts, "workspace": workspace, "emb": emb, "tags": tags or [],
        },
    )
    if supersedes:
        _q(
            """
            MATCH (new:Decision {id: $new}), (old:Decision {id: $old})
            MERGE (new)-[:SUPERSEDES]->(old)
            SET old.status = 'superseded', old.superseded_at = $ts
            """,
            {"new": nid, "old": supersedes, "ts": ts},
        )
    for fid in applies_to or []:
        _q(
            """
            MATCH (d:Decision {id: $did}), (f:File {id: $fid})
            MERGE (d)-[:APPLIES_TO]->(f)
            """,
            {"did": nid, "fid": fid},
        )
    # Cross-project applicability — link to other :Workspace nodes
    for proj in applies_to_projects or []:
        _ensure_workspace_node(proj)
        _q(
            """
            MATCH (d:Decision {id: $did}), (w:Workspace {id: $proj})
            MERGE (d)-[:APPLIES_TO]->(w)
            """,
            {"did": nid, "proj": proj},
        )

    # Audit mirror in DuckDB — SQL-queryable decision history.
    try:
        conn = _ledger_init()
        with _ledger_lock:
            conn.execute(
                "INSERT INTO decisions_audit VALUES (?, ?, ?, ?, ?, ?)",
                (nid, datetime.now(timezone.utc), workspace, summary, rationale, supersedes),
            )
    except Exception:
        pass
    _ledger_record_event(
        workspace=workspace, kind="decision", tool="memory__record_decision",
        payload=summary[:500],
    )
    return {"id": nid, "workspace": workspace, "supersedes": supersedes}


@mcp.tool
def record_pattern(
    name: str,
    context: str,
    example: str,
    workspace: str = "common",
    language: str = "any",
) -> dict[str, Any]:
    """Capture a reusable solution pattern.

    Args:
        name: Short imperative name (e.g. 'retry-with-jitter').
        context: When this pattern applies.
        example: Concrete code or steps.
        workspace: 'common' for framework-level patterns; specific workspace for project-bound.
        language: Programming language or 'any'.
    """
    full = f"Pattern: {name}\nLanguage: {language}\nContext: {context}\n\nExample:\n{example}"
    emb = _embed(full)
    nid = _uid()
    ts = _now_ms()
    _ensure_workspace_node(workspace)
    _q(
        """
        MATCH (w:Workspace {id: $workspace})
        CREATE (p:Pattern {
            id: $id, name: $name, language: $language,
            context: $context, example: $example, text: $full,
            created_at: $ts, workspace: $workspace, embedding: vecf32($emb)
        })
        MERGE (w)-[:CONTAINS]->(p)
        SET w.updated_at = $ts
        """,
        {
            "id": nid, "name": name, "language": language,
            "context": context, "example": example, "full": full,
            "ts": ts, "workspace": workspace, "emb": emb,
        },
    )
    return {"id": nid, "name": name, "workspace": workspace}


@mcp.tool
def record_antipattern(
    name: str,
    problem: str,
    fix: str,
    workspace: str = "common",
) -> dict[str, Any]:
    """Capture a failure mode + its correction.

    Args:
        name: Short imperative name (e.g. 'no-retry-on-transient').
        problem: What went wrong and why.
        fix: The correct approach.
        workspace: 'common' for cross-project, specific workspace for project-bound.
    """
    full = f"Antipattern: {name}\nProblem: {problem}\nFix: {fix}"
    emb = _embed(full)
    nid = _uid()
    ts = _now_ms()
    _ensure_workspace_node(workspace)
    _q(
        """
        MATCH (w:Workspace {id: $workspace})
        CREATE (a:Antipattern {
            id: $id, name: $name, problem: $problem, fix: $fix, text: $full,
            created_at: $ts, workspace: $workspace, embedding: vecf32($emb)
        })
        MERGE (w)-[:CONTAINS]->(a)
        SET w.updated_at = $ts
        """,
        {
            "id": nid, "name": name, "problem": problem, "fix": fix, "full": full,
            "ts": ts, "workspace": workspace, "emb": emb,
        },
    )
    return {"id": nid, "name": name, "workspace": workspace}


# ═════════════════════════════════════════════════════════════════════════
# Plan / Task DAG tools
# ═════════════════════════════════════════════════════════════════════════

@mcp.tool
def plan_create(
    workspace: str,
    goal: str,
    steps: list[str],
    dag_run_id: str | None = None,
) -> dict[str, Any]:
    """Persist a plan as a chain of :Task nodes (one per step) with :DEPENDS_ON edges.

    Args:
        workspace: Workspace id.
        goal: High-level goal this plan serves.
        steps: Ordered list of step descriptions.
        dag_run_id: Optional grouping id; generated if omitted.
    """
    run_id = dag_run_id or _uid()
    ts = _now_ms()
    task_ids: list[str] = []
    _ensure_workspace_node(workspace)
    prev_id: str | None = None
    for i, step in enumerate(steps):
        tid = _uid()
        emb = _embed(f"{goal} — step: {step}")
        _q(
            """
            MATCH (w:Workspace {id: $workspace})
            CREATE (t:Task {
                id: $id, goal: $goal, step: $step, step_index: $i,
                status: 'pending', created_at: $ts, workspace: $workspace,
                dag_run_id: $run_id, embedding: vecf32($emb)
            })
            MERGE (w)-[:CONTAINS]->(t)
            SET w.updated_at = $ts
            """,
            {
                "id": tid, "goal": goal, "step": step, "i": i, "ts": ts,
                "workspace": workspace, "run_id": run_id, "emb": emb,
            },
        )
        if prev_id:
            _q(
                "MATCH (new:Task {id: $new}), (prev:Task {id: $prev}) "
                "MERGE (new)-[:DEPENDS_ON]->(prev)",
                {"new": tid, "prev": prev_id},
            )
        prev_id = tid
        task_ids.append(tid)
    return {"dag_run_id": run_id, "task_ids": task_ids, "workspace": workspace}


@mcp.tool
def plan_update_step(task_id: str, status: str) -> dict[str, Any]:
    """Update a :Task's status. status ∈ {pending, running, done, failed, skipped}."""
    if status not in ("pending", "running", "done", "failed", "skipped"):
        return {"error": f"invalid status: {status}"}
    ts = _now_ms()
    r = _qs(
        """
        MATCH (t:Task {id: $id})
        SET t.status = $status, t.updated_at = $ts
        RETURN t.id AS id, t.status AS status
        """,
        {"id": task_id, "status": status, "ts": ts},
    )
    return r if r else {"error": "not found"}


@mcp.tool
def plan_next_step(workspace: str, dag_run_id: str) -> dict[str, Any] | None:
    """Return the next unblocked pending task in a run (its deps are all done)."""
    # Pattern comprehension replaces EXISTS{...} for portability.
    return _qs(
        """
        MATCH (t:Task {workspace: $workspace, dag_run_id: $run_id, status: 'pending'})
        WITH t, [(t)-[:DEPENDS_ON]->(dep:Task)
                 WHERE dep.status <> 'done' AND dep.status <> 'skipped' | dep] AS blockers
        WHERE size(blockers) = 0
        RETURN t.id AS id, t.step AS step, t.step_index AS step_index, t.goal AS goal
        ORDER BY t.step_index ASC LIMIT 1
        """,
        {"workspace": workspace, "run_id": dag_run_id},
    )


@mcp.tool
def plan_complete(task_id: str, produced_file_ids: list[str] | None = None,
                  produced_decision_ids: list[str] | None = None) -> dict[str, Any]:
    """Mark a task done and link what it produced."""
    ts = _now_ms()
    _q(
        "MATCH (t:Task {id: $id}) SET t.status = 'done', t.updated_at = $ts",
        {"id": task_id, "ts": ts},
    )
    for fid in produced_file_ids or []:
        _q(
            "MATCH (t:Task {id: $tid}), (f:File {id: $fid}) MERGE (t)-[:PRODUCED]->(f)",
            {"tid": task_id, "fid": fid},
        )
    for did in produced_decision_ids or []:
        _q(
            "MATCH (t:Task {id: $tid}), (d:Decision {id: $did}) MERGE (t)-[:PRODUCED]->(d)",
            {"tid": task_id, "did": did},
        )
    return {"id": task_id, "status": "done"}


# ═════════════════════════════════════════════════════════════════════════
# Reflection — use the local LLM to distill a session into patterns
# ═════════════════════════════════════════════════════════════════════════

@mcp.tool
def distill_session(
    session: str,
    workspace: str,
    max_turns: int = 50,
) -> dict[str, Any]:
    """Ask the local LLM to extract patterns, antipatterns, and decisions from a session."""
    rows = _q(
        """
        MATCH (c:Chat {session: $session})
        RETURN c.id AS id, c.text AS text,
               coalesce(c.tags, []) AS tags,
               coalesce(c.created_at, c.ts) AS created_at
        ORDER BY coalesce(c.created_at, c.ts) DESC
        LIMIT $limit
        """,
        {"session": session, "limit": max_turns},
    )

    if not rows:
        return {"patterns": 0, "antipatterns": 0, "decisions": 0, "reason": "no chats in session"}

    rows.reverse()
    transcript = "\n\n".join(
        f"[{r['tags']}] {r['text'][:400]}" for r in rows if r.get("text")
    )

    prompt = (
        "You reviewed a session transcript. Extract ONLY genuinely reusable insights. "
        "Output strict JSON of the form:\n"
        '{"patterns": [{"name":"...","context":"...","example":"..."}], '
        '"antipatterns": [{"name":"...","problem":"...","fix":"..."}], '
        '"decisions": [{"summary":"...","rationale":"..."}]}\n'
        "If nothing reusable: return empty arrays. Be strict — no fluff.\n\n"
        f"Transcript:\n{transcript[:8000]}"
    )
    try:
        r = chat_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            temperature=0.2,
        )
        content = r.choices[0].message.content or ""
    except Exception as e:
        return {"error": f"LLM call failed: {e}"}

    import json
    m = re.search(r"\{[\s\S]*\}", content)
    if not m:
        return {"patterns": 0, "antipatterns": 0, "decisions": 0, "raw": content[:400]}
    try:
        extracted = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return {"error": f"json parse: {e}", "raw": content[:400]}

    p_ids, a_ids, d_ids = [], [], []
    for p in extracted.get("patterns", [])[:10]:
        res = record_pattern(
            name=p.get("name", "unnamed"),
            context=p.get("context", ""),
            example=p.get("example", ""),
            workspace=workspace,
        )
        p_ids.append(res["id"])
    for a in extracted.get("antipatterns", [])[:10]:
        res = record_antipattern(
            name=a.get("name", "unnamed"),
            problem=a.get("problem", ""),
            fix=a.get("fix", ""),
            workspace=workspace,
        )
        a_ids.append(res["id"])
    for d in extracted.get("decisions", [])[:10]:
        res = record_decision(
            summary=d.get("summary", ""),
            rationale=d.get("rationale", ""),
            workspace=workspace,
            tags=["distilled"],
        )
        d_ids.append(res["id"])

    # Link extracted nodes to source chats via DISTILLED_FROM
    chat_ids = [r["id"] for r in rows]
    for nid in p_ids + a_ids + d_ids:
        _q(
            """
            UNWIND $chats AS cid
            MATCH (src:Chat {id: cid})
            MATCH (n) WHERE n.id = $nid
            MERGE (n)-[:DISTILLED_FROM]->(src)
            """,
            {"chats": chat_ids, "nid": nid},
        )

    return {
        "patterns": len(p_ids),
        "antipatterns": len(a_ids),
        "decisions": len(d_ids),
        "pattern_ids": p_ids,
        "antipattern_ids": a_ids,
        "decision_ids": d_ids,
    }


# ═════════════════════════════════════════════════════════════════════════
# Scaffolding — default Docker+Mongo test-app template
# ═════════════════════════════════════════════════════════════════════════

TEMPLATES_ROOT = os.getenv("TEMPLATES_ROOT", "/opt/templates/docker-mongo-app")


@mcp.tool
def scaffold_test_app(
    name: str,
    language: str = "python",
    workspace: str | None = None,
    app_port: int = 3000,
    mongo_port: int = 27017,
) -> dict[str, Any]:
    """Create a new Docker + MongoDB test app at /workspace/<name>/."""
    import shutil
    from pathlib import Path

    if not re.match(r"^[a-z][a-z0-9-]{1,38}[a-z0-9]$", name):
        return {"error": f"invalid name '{name}' — use kebab-case, 3-40 chars"}
    if language not in ("python", "node"):
        return {"error": f"unsupported language '{language}' — use python or node"}

    dest = Path(f"/workspace/{name}")
    if dest.exists():
        return {"error": f"{dest} already exists"}

    src_lang = Path(TEMPLATES_ROOT) / language
    src_common = Path(TEMPLATES_ROOT) / "common"
    if not src_lang.is_dir() or not src_common.is_dir():
        return {"error": f"template root missing: {TEMPLATES_ROOT}"}

    dest.mkdir(parents=True)
    for src_dir in (src_lang, src_common):
        for f in src_dir.iterdir():
            if f.is_file():
                shutil.copy(f, dest / f.name)

    subs = {
        "{{APP_NAME}}": name,
        "{{APP_PORT}}": str(app_port),
        "{{MONGO_PORT}}": str(mongo_port),
        "{{TIMESTAMP}}": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    for f in dest.iterdir():
        if f.is_file():
            try:
                txt = f.read_text()
            except UnicodeDecodeError:
                continue
            for k, v in subs.items():
                txt = txt.replace(k, v)
            f.write_text(txt)

    ws = workspace or name
    create_workspace(
        id=ws,
        name=name,
        description=f"Docker+Mongo {language} test app scaffolded by claude-mini",
        tech_stack=[language, "docker", "mongodb"],
    )
    record_decision(
        summary=f"Scaffolded {name} as Docker+Mongo {language} app",
        rationale=(
            f"User's default for test apps is a docker-compose stack with app container "
            f"({language}) + mongo:7, healthcheck, and Makefile. App on :{app_port}, mongo on :{mongo_port}."
        ),
        workspace=ws,
        tags=["scaffold", language, "docker", "mongodb"],
    )

    files = sorted(f.name for f in dest.iterdir() if f.is_file())
    return {
        "path": str(dest),
        "language": language,
        "workspace": ws,
        "app_port": app_port,
        "mongo_port": mongo_port,
        "files": files,
        "next_steps": [
            f"cd {dest}",
            "make up     # builds + runs app + mongo",
            "make health # curl /healthz",
        ],
    }


# ═════════════════════════════════════════════════════════════════════════
# Ledger — DuckDB-backed agent/event/decision audit trail
# ═════════════════════════════════════════════════════════════════════════

@mcp.tool
def ledger_record_event(
    kind: str,
    workspace: str | None = None,
    session_id: str | None = None,
    agent: str | None = None,
    tool: str | None = None,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    latency_ms: float | None = None,
    payload: str | None = None,
) -> dict[str, Any]:
    """Append an event row to the DuckDB ledger.

    Use for: tool_call, tool_result, llm_turn, user_msg, error, decision, plan_step.

    Args:
        kind: Event type (required).
        workspace: Workspace id.
        session_id: Session grouping id.
        agent: Agent that produced the event (e.g. claude-mini, architect).
        tool: MCP tool name if applicable.
        tokens_in/tokens_out: Token usage for LLM turns.
        latency_ms: Duration in milliseconds.
        payload: JSON-stringified or short text payload (truncate before calling).
    """
    try:
        conn = _ledger_init()
        with _ledger_lock:
            conn.execute(
                """
                INSERT INTO events (workspace, session_id, agent, kind, tool,
                                    tokens_in, tokens_out, latency_ms, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (workspace, session_id, agent, kind, tool,
                 tokens_in, tokens_out, latency_ms, payload),
            )
        return {"ok": True, "kind": kind}
    except Exception as e:
        return {"ok": False, "error": str(e)[:200]}


@mcp.tool
def ledger_session_summary(session_id: str) -> dict[str, Any]:
    """Aggregate stats for a session: turn counts by kind, total tokens, duration."""
    try:
        conn = _ledger_init()
        with _ledger_lock:
            row = conn.execute(
                """
                SELECT count(*) AS events,
                       min(ts) AS first_ts,
                       max(ts) AS last_ts,
                       sum(coalesce(tokens_in, 0))  AS tokens_in,
                       sum(coalesce(tokens_out, 0)) AS tokens_out
                FROM events WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            by_kind = conn.execute(
                "SELECT kind, count(*) FROM events WHERE session_id = ? GROUP BY kind ORDER BY 2 DESC",
                (session_id,),
            ).fetchall()
        if not row or row[0] == 0:
            return {"session_id": session_id, "events": 0}
        return {
            "session_id": session_id,
            "events": row[0],
            "first_ts": row[1].isoformat() if row[1] else None,
            "last_ts":  row[2].isoformat() if row[2] else None,
            "tokens_in": row[3],
            "tokens_out": row[4],
            "by_kind": [{"kind": k, "count": c} for k, c in by_kind],
        }
    except Exception as e:
        return {"error": str(e)[:200]}


@mcp.tool
def ledger_workspace_activity(
    workspace: str | None = None,
    days: int = 7,
) -> dict[str, Any]:
    """Event counts by day for a workspace over the last N days."""
    try:
        conn = _ledger_init()
        with _ledger_lock:
            rows = conn.execute(
                f"""
                SELECT date_trunc('day', ts) AS day,
                       kind,
                       count(*) AS n
                FROM events
                WHERE ($1 IS NULL OR workspace = $1)
                  AND ts >= now() - INTERVAL '{int(days)}' DAY
                GROUP BY day, kind
                ORDER BY day DESC, n DESC
                """,
                (workspace,),
            ).fetchall()
        return {
            "workspace": workspace or "all",
            "days": days,
            "rows": [
                {"day": d.isoformat() if d else None, "kind": k, "count": n}
                for (d, k, n) in rows
            ],
        }
    except Exception as e:
        return {"error": str(e)[:200]}


@mcp.tool
def ledger_query(
    name: str,
    workspace: str | None = None,
    session_id: str | None = None,
    days: int = 7,
    limit: int = 50,
) -> dict[str, Any]:
    """Run a named read-only query. Safer than raw SQL — names are whitelisted.

    Args:
        name: One of: recent_events, events_by_kind, top_tools, token_usage_daily,
              session_events, recent_decisions.
        workspace: Optional workspace filter.
        session_id: Required for session_events.
        days: Lookback window (used by events_by_kind, top_tools, token_usage_daily).
        limit: Max rows for list-shaped queries.
    """
    sql = _NAMED_QUERIES.get(name)
    if not sql:
        return {"error": f"unknown query '{name}'", "available": sorted(_NAMED_QUERIES.keys())}
    # DuckDB named-param binding is strict: every $name in the dict must be used
    # in the SQL. Filter to only the ones this query references.
    all_params = {"workspace": workspace, "session_id": session_id, "days": days, "limit": limit}
    referenced = set(re.findall(r"\$([a-zA-Z_][a-zA-Z0-9_]*)", sql))
    params = {k: v for k, v in all_params.items() if k in referenced}
    try:
        conn = _ledger_init()
        with _ledger_lock:
            cur = conn.execute(sql, params)
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall()
        return {
            "name": name,
            "columns": cols,
            "rows": [dict(zip(cols, r)) for r in rows],
        }
    except Exception as e:
        return {"error": str(e)[:200]}


@mcp.tool
def ledger_sql_readonly(sql: str, limit: int = 200) -> dict[str, Any]:
    """Read-only SQL escape hatch. Accepts SELECT / WITH only; rejects every mutating
    keyword. Results capped at `limit` rows.

    Use named `ledger_query` first; reach for this only when a one-off aggregation isn't covered.
    """
    if not _READONLY_HEAD.match(sql or ""):
        return {"error": "only SELECT / WITH statements are allowed"}
    if _FORBIDDEN_SQL.search(sql):
        return {"error": "forbidden keyword in SQL (mutating/DDL/PRAGMA/ATTACH)"}
    try:
        conn = _ledger_init()
        with _ledger_lock:
            cur = conn.execute(sql)
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchmany(limit)
        return {
            "columns": cols,
            "rows": [dict(zip(cols, r)) for r in rows],
            "truncated": len(rows) == limit,
        }
    except Exception as e:
        return {"error": str(e)[:300]}


# ═════════════════════════════════════════════════════════════════════════
# Health
# ═════════════════════════════════════════════════════════════════════════

@mcp.tool
def health() -> dict[str, Any]:
    """Verify FalkorDB + DuckDB + embedding + rerank + chat LLM connectivity."""
    status: dict[str, Any] = {
        "falkordb": False, "duckdb": False,
        "embed": False, "rerank": False, "chat": False,
    }
    try:
        r = _q("RETURN 1 AS ok")
        status["falkordb"] = bool(r) and r[0].get("ok") == 1
        status["falkordb_graph"] = FALKORDB_GRAPH
    except Exception as e:
        status["falkordb_error"] = str(e)[:200]
    try:
        conn = _ledger_init()
        with _ledger_lock:
            n = conn.execute("SELECT count(*) FROM events").fetchone()[0]
        status["duckdb"] = True
        status["duckdb_events"] = n
        status["duckdb_path"] = DUCKDB_PATH
    except Exception as e:
        status["duckdb_error"] = str(e)[:200]
    try:
        emb = _embed("healthcheck")
        status["embed"] = True
        status["embed_dim"] = len(emb)
    except Exception as e:
        status["embed_error"] = str(e)[:200]
    try:
        r = _rerank("health", ["doc a", "doc b"], top_n=2)
        status["rerank"] = r is not None and len(r) > 0
        if r:
            status["rerank_scores"] = [round(x.get("relevance_score", 0), 4) for x in r]
    except Exception as e:
        status["rerank_error"] = str(e)[:200]
    try:
        r = chat_client.models.list()
        status["chat"] = True
        status["chat_models"] = [m.id for m in r.data][:3]
    except Exception as e:
        status["chat_error"] = str(e)[:200]
    return status


if __name__ == "__main__":
    mcp.run(transport="sse", host=MEM_MCP_HOST, port=MEM_MCP_PORT)
