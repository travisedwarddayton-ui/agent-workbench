"""Workbench memory MCP — Neo4j + Jina v2, workspace-rooted.

Tool families:
  - workspace: create_workspace, list_workspaces
  - memory:    remember, recall, trace
  - decision:  record_decision, record_pattern, record_antipattern
  - plan:      plan_create, plan_update_step, plan_next_step, plan_complete
  - reflect:   distill_session
  - misc:      health
"""
from __future__ import annotations

import os
import time
import uuid
from typing import Any

from fastmcp import FastMCP
from neo4j import GraphDatabase
from openai import OpenAI


# ── config ────────────────────────────────────────────────────────────────
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://172.22.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "cae2026graph")
NEO4J_DB = os.getenv("NEO4J_DB", "neo4j")

EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "http://127.0.0.1:8081/v1")
EMBED_MODEL = os.getenv("EMBED_MODEL", "jina-code-v2")

RERANK_BASE_URL = os.getenv("RERANK_BASE_URL", "http://127.0.0.1:8083")
RERANK_MODEL = os.getenv("RERANK_MODEL", "qwen3-reranker")

CHAT_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.6-35b-a3b")

MEM_MCP_HOST = os.getenv("MEM_MCP_HOST", "0.0.0.0")
MEM_MCP_PORT = int(os.getenv("MEM_MCP_PORT", "8765"))


# ── clients ───────────────────────────────────────────────────────────────
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
embed_client = OpenAI(base_url=EMBED_BASE_URL, api_key="sk-local")
chat_client = OpenAI(base_url=CHAT_BASE_URL, api_key="sk-local-workbench")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _uid() -> str:
    return str(uuid.uuid4())


def _embed(text: str) -> list[float]:
    r = embed_client.embeddings.create(model=EMBED_MODEL, input=text)
    return r.data[0].embedding


def _rerank(query: str, documents: list[str], top_n: int) -> list[dict[str, Any]] | None:
    """Cross-encoder rerank via Qwen3-Reranker. Returns list of {index, relevance_score}.

    Returns None on failure so caller can fall back to cosine order.
    """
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


def _ensure_workspace_node(tx, workspace: str) -> None:
    """MERGE a :Workspace node and ensure its embedding exists.

    If workspace is new, embed its id as a starter; the caller can update
    with a real name/description via create_workspace.
    """
    tx.run(
        """
        MERGE (w:Workspace {id: $id})
        ON CREATE SET
          w.name = $id,
          w.description = '',
          w.tech_stack = [],
          w.created_at = $ts,
          w.embedding = $emb
        """,
        id=workspace, ts=_now_ms(), emb=_embed(workspace),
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
    with driver.session(database=NEO4J_DB) as s:
        s.run(
            """
            MERGE (w:Workspace {id: $id})
            ON CREATE SET w.created_at = $ts
            SET w.name = $name,
                w.description = $description,
                w.tech_stack = $tech_stack,
                w.embedding = $emb,
                w.updated_at = $ts
            """,
            id=id, name=name, description=description,
            tech_stack=tech_stack or [], emb=emb, ts=ts,
        )
    return {"id": id, "name": name, "dim": len(emb)}


@mcp.tool
def list_workspaces() -> list[dict[str, Any]]:
    """List all :Workspace nodes, most-recently-touched first."""
    with driver.session(database=NEO4J_DB) as s:
        result = s.run(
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
        return [dict(r) for r in result]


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

    with driver.session(database=NEO4J_DB) as s:
        s.execute_write(_ensure_workspace_node, workspace)
        s.run(
            f"""
            MATCH (w:Workspace {{id: $workspace}})
            CREATE (n:{label} {{
                id: $id, text: $text, created_at: $ts,
                workspace: $workspace, embedding: $emb,
                tags: $tags, session: $session
            }})
            MERGE (w)-[:CONTAINS]->(n)
            SET w.updated_at = $ts
            """,
            id=nid, text=text, ts=ts, workspace=workspace, emb=emb,
            tags=tags, session=session or "default",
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

    Phase 1: fetch 4×k candidates by cosine similarity (fast, recall-oriented).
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
    index_by_kind = {
        "chat": "chat_embedding",
        "decision": "decision_embedding",
        "pattern": "pattern_embedding",
        "antipattern": "antipattern_embedding",
        "evidence": "evidence_embedding",
        "task": "task_embedding",
        "workspace": "workspace_embedding",
    }
    indexes = [index_by_kind[kind]] if kind in index_by_kind else list(index_by_kind.values())

    # Phase 1: over-fetch candidates from each matching vector index
    candidate_k = k * 4 if rerank else k * 3
    merged: list[dict[str, Any]] = []
    with driver.session(database=NEO4J_DB) as s:
        for idx in indexes:
            result = s.run(
                """
                CALL db.index.vector.queryNodes($index, $k, $emb)
                YIELD node, score
                WHERE $workspace IS NULL
                   OR node.workspace = $workspace
                   OR (node:Workspace AND node.id = $workspace)
                RETURN node.id AS id,
                       coalesce(node.text, node.summary, node.name) AS text,
                       labels(node) AS labels,
                       coalesce(node.tags, []) AS tags,
                       coalesce(node.workspace, node.id) AS workspace,
                       coalesce(node.created_at, node.ts) AS created_at,
                       score
                """,
                index=idx, k=candidate_k, emb=emb, workspace=workspace,
            )
            merged.extend(dict(r) for r in result)

    # Dedup by id, keep highest cosine score per node
    seen: dict[str, dict[str, Any]] = {}
    for m in merged:
        if m["id"] not in seen or m["score"] > seen[m["id"]]["score"]:
            seen[m["id"]] = m
    merged = list(seen.values())
    merged.sort(key=lambda x: x["score"], reverse=True)

    if not rerank or not merged:
        return merged[:k]

    # Phase 2: rerank top candidates with Qwen3-Reranker cross-encoder
    top_candidates = merged[: k * 4]
    rerank_results = _rerank(query, [c["text"] or "" for c in top_candidates], top_n=k)

    if rerank_results is None:
        # Reranker unavailable — fall back to cosine order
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
    with driver.session(database=NEO4J_DB) as s:
        rows = s.run(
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
            workspace=workspace, limit=limit,
        ).data()

    items: list[dict[str, Any]] = []
    from datetime import datetime, timezone
    for r in rows:
        sess = r["session"]
        # Pull related decisions for this session
        with driver.session(database=NEO4J_DB) as s:
            dec_rows = s.run(
                """
                MATCH (c:Chat {session: $sess})<-[:DISTILLED_FROM]-(d:Decision)
                RETURN d.summary AS summary, d.id AS id
                LIMIT 3
                UNION
                MATCH (c:Chat {session: $sess})
                WITH c ORDER BY c.created_at LIMIT 100
                MATCH (w:Workspace {id: coalesce(c.workspace, 'unassigned')})-[:CONTAINS]->(d:Decision)
                WHERE d.created_at >= c.created_at - 300000
                  AND d.created_at <= c.created_at + 300000
                RETURN d.summary AS summary, d.id AS id
                LIMIT 3
                """,
                sess=sess,
            ).data()
        decisions = [{"id": d["id"][:8], "summary": d["summary"][:120]} for d in dec_rows if d.get("summary")]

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

    # Markdown view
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
    label_filter = f"AND ANY(l IN labels(n) WHERE l = $kind)" if kind else ""
    cap = kind[0].upper() + kind[1:].lower() if kind else None
    with driver.session(database=NEO4J_DB) as s:
        result = s.run(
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
            workspace=workspace, limit=limit, kind=cap,
        )
        return [dict(r) for r in result]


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
) -> dict[str, Any]:
    """Create a :Decision node (summary + rationale), vectorised on the full text.

    Args:
        summary: One-sentence statement of the choice made.
        rationale: The 'why'. Multi-sentence OK.
        workspace: Workspace id.
        tags: Topic tags.
        supersedes: Optional id of an older :Decision this replaces (adds [:SUPERSEDES]).
        applies_to: Optional list of :File ids this decision constrains.
    """
    full = f"{summary}\n\nRationale: {rationale}"
    emb = _embed(full)
    nid = _uid()
    ts = _now_ms()

    with driver.session(database=NEO4J_DB) as s:
        s.execute_write(_ensure_workspace_node, workspace)
        s.run(
            """
            MATCH (w:Workspace {id: $workspace})
            CREATE (d:Decision {
                id: $id, summary: $summary, rationale: $rationale, text: $full,
                created_at: $ts, workspace: $workspace,
                embedding: $emb, tags: $tags, status: 'active'
            })
            MERGE (w)-[:CONTAINS]->(d)
            SET w.updated_at = $ts
            """,
            id=nid, summary=summary, rationale=rationale, full=full,
            ts=ts, workspace=workspace, emb=emb, tags=tags or [],
        )
        if supersedes:
            s.run(
                """
                MATCH (new:Decision {id: $new}), (old:Decision {id: $old})
                MERGE (new)-[:SUPERSEDES]->(old)
                SET old.status = 'superseded', old.superseded_at = $ts
                """,
                new=nid, old=supersedes, ts=ts,
            )
        for fid in applies_to or []:
            s.run(
                """
                MATCH (d:Decision {id: $did}), (f:File {id: $fid})
                MERGE (d)-[:APPLIES_TO]->(f)
                """,
                did=nid, fid=fid,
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
    with driver.session(database=NEO4J_DB) as s:
        s.execute_write(_ensure_workspace_node, workspace)
        s.run(
            """
            MATCH (w:Workspace {id: $workspace})
            CREATE (p:Pattern {
                id: $id, name: $name, language: $language,
                context: $context, example: $example, text: $full,
                created_at: $ts, workspace: $workspace, embedding: $emb
            })
            MERGE (w)-[:CONTAINS]->(p)
            SET w.updated_at = $ts
            """,
            id=nid, name=name, language=language,
            context=context, example=example, full=full,
            ts=ts, workspace=workspace, emb=emb,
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
    with driver.session(database=NEO4J_DB) as s:
        s.execute_write(_ensure_workspace_node, workspace)
        s.run(
            """
            MATCH (w:Workspace {id: $workspace})
            CREATE (a:Antipattern {
                id: $id, name: $name, problem: $problem, fix: $fix, text: $full,
                created_at: $ts, workspace: $workspace, embedding: $emb
            })
            MERGE (w)-[:CONTAINS]->(a)
            SET w.updated_at = $ts
            """,
            id=nid, name=name, problem=problem, fix=fix, full=full,
            ts=ts, workspace=workspace, emb=emb,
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
    with driver.session(database=NEO4J_DB) as s:
        s.execute_write(_ensure_workspace_node, workspace)
        prev_id: str | None = None
        for i, step in enumerate(steps):
            tid = _uid()
            emb = _embed(f"{goal} — step: {step}")
            s.run(
                """
                MATCH (w:Workspace {id: $workspace})
                CREATE (t:Task {
                    id: $id, goal: $goal, step: $step, step_index: $i,
                    status: 'pending', created_at: $ts, workspace: $workspace,
                    dag_run_id: $run_id, embedding: $emb
                })
                MERGE (w)-[:CONTAINS]->(t)
                SET w.updated_at = $ts
                """,
                id=tid, goal=goal, step=step, i=i, ts=ts,
                workspace=workspace, run_id=run_id, emb=emb,
            )
            if prev_id:
                s.run(
                    "MATCH (new:Task {id: $new}), (prev:Task {id: $prev}) "
                    "MERGE (new)-[:DEPENDS_ON]->(prev)",
                    new=tid, prev=prev_id,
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
    with driver.session(database=NEO4J_DB) as s:
        r = s.run(
            """
            MATCH (t:Task {id: $id})
            SET t.status = $status, t.updated_at = $ts
            RETURN t.id AS id, t.status AS status
            """,
            id=task_id, status=status, ts=ts,
        ).single()
    return dict(r) if r else {"error": "not found"}


@mcp.tool
def plan_next_step(workspace: str, dag_run_id: str) -> dict[str, Any] | None:
    """Return the next unblocked pending task in a run (its deps are all done)."""
    with driver.session(database=NEO4J_DB) as s:
        r = s.run(
            """
            MATCH (t:Task {workspace: $workspace, dag_run_id: $run_id, status: 'pending'})
            WHERE NOT EXISTS {
                MATCH (t)-[:DEPENDS_ON]->(dep:Task)
                WHERE dep.status <> 'done' AND dep.status <> 'skipped'
            }
            RETURN t.id AS id, t.step AS step, t.step_index AS step_index, t.goal AS goal
            ORDER BY t.step_index ASC LIMIT 1
            """,
            workspace=workspace, run_id=dag_run_id,
        ).single()
    return dict(r) if r else None


@mcp.tool
def plan_complete(task_id: str, produced_file_ids: list[str] | None = None,
                  produced_decision_ids: list[str] | None = None) -> dict[str, Any]:
    """Mark a task done and link what it produced."""
    ts = _now_ms()
    with driver.session(database=NEO4J_DB) as s:
        s.run(
            "MATCH (t:Task {id: $id}) SET t.status = 'done', t.updated_at = $ts",
            id=task_id, ts=ts,
        )
        for fid in produced_file_ids or []:
            s.run(
                "MATCH (t:Task {id: $tid}), (f:File {id: $fid}) MERGE (t)-[:PRODUCED]->(f)",
                tid=task_id, fid=fid,
            )
        for did in produced_decision_ids or []:
            s.run(
                "MATCH (t:Task {id: $tid}), (d:Decision {id: $did}) MERGE (t)-[:PRODUCED]->(d)",
                tid=task_id, did=did,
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
    """Ask the local LLM to extract patterns, antipatterns, and decisions from a session.

    Writes new :Pattern / :Antipattern / :Decision nodes linked to the originating :Chat nodes
    via :DISTILLED_FROM edges. Returns counts and ids.

    Args:
        session: Session id to review.
        workspace: Workspace to attribute extracted nodes to.
        max_turns: Max recent chat turns to include in the reflection prompt.
    """
    with driver.session(database=NEO4J_DB) as s:
        rows = s.run(
            """
            MATCH (c:Chat {session: $session})
            RETURN c.id AS id, c.text AS text,
                   coalesce(c.tags, []) AS tags,
                   coalesce(c.created_at, c.ts) AS created_at
            ORDER BY coalesce(c.created_at, c.ts) DESC
            LIMIT $limit
            """,
            session=session, limit=max_turns,
        ).data()

    if not rows:
        return {"patterns": 0, "antipatterns": 0, "decisions": 0, "reason": "no chats in session"}

    rows.reverse()  # chronological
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

    import json, re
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
    with driver.session(database=NEO4J_DB) as s:
        chat_ids = [r["id"] for r in rows]
        for nid in p_ids + a_ids + d_ids:
            s.run(
                """
                MATCH (src:Chat) WHERE src.id IN $chats
                MATCH (n) WHERE n.id = $nid
                MERGE (n)-[:DISTILLED_FROM]->(src)
                """,
                chats=chat_ids, nid=nid,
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
# Health
# ═════════════════════════════════════════════════════════════════════════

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
    """Create a new Docker + MongoDB test app at /workspace/<name>/.

    Default scaffold: app container (python/node) + mongo:7 via docker-compose,
    with Makefile, healthcheck, and minimal CRUD endpoints.

    Args:
        name: kebab-case app name (becomes directory + docker project name).
        language: 'python' (FastAPI) or 'node' (Express).
        workspace: memory workspace id to attach this project to. Defaults to `name`.
        app_port: host-side port for the app (default 3000).
        mongo_port: host-side port for mongo (default 27017).
    """
    import shutil
    import re
    from pathlib import Path
    from datetime import datetime, timezone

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

    # Substitute placeholders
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

    # Attach to a workspace in the memory graph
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
# Health
# ═════════════════════════════════════════════════════════════════════════

@mcp.tool
def health() -> dict[str, Any]:
    """Verify Neo4j + embedding + rerank + chat LLM connectivity."""
    status = {"neo4j": False, "embed": False, "rerank": False, "chat": False}
    try:
        with driver.session(database=NEO4J_DB) as s:
            s.run("RETURN 1").consume()
        status["neo4j"] = True
    except Exception as e:
        status["neo4j_error"] = str(e)[:200]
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
