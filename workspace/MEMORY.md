# MEMORY.md — Long-Term Memory Reference

This document is the definitive spec for the Neo4j-backed memory system used by every agent on the workbench.

Start here: **read `AGENTS.md` first** for behaviour. This file is the API + schema reference.

---

## Stack

| Layer | Tech | Endpoint |
|---|---|---|
| Graph store | **Neo4j 5.26 Community** (database `neo4j`) | `bolt://host.docker.internal:7687` |
| Embedder | **jina-embeddings-v2-base-code** (Q8_0, 768-dim, unit-normalized) on CPU | `http://127.0.0.1:8081/v1` |
| MCP service | **mem-mcp** (FastMCP SSE) | `http://127.0.0.1:8765/sse` |
| Auto-capture | **session-tailer** (polls OpenClaw session JSONL every 2 s) | logs chat turns as `:Chat {tags:["auto",role,agent]}` |

Why these choices (stored as decisions — see `recall("embedding model rationale")`):
- Jina Code v2: code-aware, mean pooling, fits on CPU so RTX 4090 stays dedicated to Qwen3.6.
- Neo4j Community: vector indexes (5.11+) + free; single DB constraint is fine since we namespace via `:Workspace`.

---

## Schema (Neo4j, 768-dim cosine)

### Nodes — every one has `id` (UUID), `created_at` (epoch ms), `workspace` (string)

```cypher
(:Workspace   {id, name, description, tech_stack:[], created_at, embedding})
(:Chat        {id, role, text, created_at, workspace, embedding, tags:[]})
(:Decision    {id, summary, rationale, created_at, workspace, embedding, tags:[], status})
(:Task        {id, goal, status, created_at, workspace, embedding, dag_run_id})
(:Pattern     {id, name, language, context, example, created_at, workspace, embedding})
(:Antipattern {id, name, problem, fix, created_at, workspace, embedding})
(:File        {id, path, sha, created_at, workspace})
(:Evidence    {id, source, text, created_at, workspace, embedding})
(:Entity      {id, name, kind, created_at})
```

### Edges

```cypher
(:Workspace)-[:CONTAINS]->(*)                 // single containment edge, all non-Entity nodes
(:Decision)-[:BASED_ON]->(:Chat|:Evidence|:File)
(:Decision)-[:SUPERSEDES]->(:Decision)         // history preserved
(:Decision)-[:APPLIES_TO]->(:File)
(:Task)-[:DEPENDS_ON]->(:Task)                 // DAG
(:Task)-[:PRODUCED]->(:File|:Decision)
(:Task)-[:RUN_BY]->(:Agent|:Workspace)
(:Chat|:Decision|:Pattern)-[:MENTIONS]->(:Entity)
(:Pattern)-[:OPPOSES]->(:Antipattern)
```

### Constraints (uniqueness)

```cypher
CREATE CONSTRAINT workspace_id   FOR (w:Workspace)   REQUIRE w.id IS UNIQUE;
CREATE CONSTRAINT chat_id        FOR (c:Chat)        REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT decision_id    FOR (d:Decision)    REQUIRE d.id IS UNIQUE;
CREATE CONSTRAINT task_id        FOR (t:Task)        REQUIRE t.id IS UNIQUE;
CREATE CONSTRAINT pattern_id     FOR (p:Pattern)     REQUIRE p.id IS UNIQUE;
CREATE CONSTRAINT antipattern_id FOR (a:Antipattern) REQUIRE a.id IS UNIQUE;
CREATE CONSTRAINT file_id        FOR (f:File)        REQUIRE f.id IS UNIQUE;
CREATE CONSTRAINT evidence_id    FOR (e:Evidence)    REQUIRE e.id IS UNIQUE;
CREATE CONSTRAINT entity_name    FOR (e:Entity)      REQUIRE e.name IS UNIQUE;
```

### Vector indexes (all 768-dim, cosine)

Every embedded label gets an index with the naming pattern `<label>_embedding`:
`workspace_embedding`, `chat_embedding`, `decision_embedding`, `task_embedding`, `pattern_embedding`, `antipattern_embedding`, `evidence_embedding`.

---

## MCP tool API (`memory.*`)

Hosted at `http://127.0.0.1:8765/sse`. Every tool takes `workspace` (required unless noted).

### `memory.recall(query, k=5, kind=None, workspace=None)`
Semantic search. If `workspace` omitted, searches across all. If `kind` in `{chat, decision, task, pattern, antipattern, evidence}`, filters that label. Returns top-k by cosine similarity with node id, text, labels, tags, timestamp, score.

### `memory.remember(text, kind, tags, workspace, session=None)`
Create a `:Chat | :Decision | :Evidence | :Pattern | :Antipattern` node. Automatically stamps `created_at = now()`, generates UUID, embeds text via Jina v2, attaches to its workspace.

### `memory.create_workspace(id, name, description="", tech_stack=[])`
Seed a new `:Workspace` root. Embedding generated from `name + description`.

### `memory.list_workspaces()`
Return all workspaces ordered by most recently touched.

### `memory.record_decision(summary, rationale, workspace, tags=[], supersedes=None, applies_to=[])`
Higher-level than `remember`. Creates `:Decision`, links `SUPERSEDES` to given ids, `APPLIES_TO` file paths. Use this when logging architectural choices.

### `memory.record_task(goal, workspace, depends_on=[], dag_run_id=None)`
Create a `:Task` node with DAG edges. Pair with `memory.complete_task(task_id, produced=[file_ids, decision_ids])`.

### `memory.record_pattern(name, language, context, example, workspace)`
Capture a reusable solution. Recall via `memory.recall(query, kind="pattern")`.

### `memory.trace(workspace, limit=20)`
Recent activity (any node kind) in a workspace, newest first.

### `memory.health()`
`{neo4j: bool, embed: bool, embed_dim: int}`.

---

## Query recipes (Cypher — for when you need raw power)

You can call these via `mem-mcp` if we add a `cypher` tool, or via the Neo4j browser at `http://192.168.1.22:7474`.

```cypher
// All decisions ever made in a workspace, newest first
MATCH (w:Workspace {id: $workspace})-[:CONTAINS]->(d:Decision)
RETURN d ORDER BY d.created_at DESC;

// Decision history for a file (what's been decided about it and why)
MATCH (f:File {path: $path})<-[:APPLIES_TO]-(d:Decision)
OPTIONAL MATCH (d)-[:SUPERSEDES*]->(older:Decision)
RETURN d, collect(older) AS supersedes;

// Task DAG for a specific run
MATCH (t:Task {dag_run_id: $run_id})
OPTIONAL MATCH (t)-[:DEPENDS_ON]->(parent:Task)
RETURN t, collect(parent) AS deps;

// Semantic + graph-expansion retrieval
// (1) vector search, (2) pull related decisions/patterns one hop out
CALL db.index.vector.queryNodes('chat_embedding', 10, $qvec) YIELD node, score
MATCH (node)<-[:CONTAINS]-(w:Workspace)
OPTIONAL MATCH (node)-[:BASED_ON]-(d:Decision)
RETURN node, score, w.id AS workspace, collect(d) AS related_decisions;
```

---

## Rules of thumb

1. **Recall first, answer second.** No exceptions for non-trivial queries.
2. **Decision, not opinion.** If you're about to say "I think…", stop. Either recall a prior decision, or create one.
3. **Time matters.** `created_at` on everything — queries like "what did we think about auth *last week*" must work.
4. **Supersede, don't mutate.** Old wrong decisions are valuable training data — never delete.
5. **Ask if workspace unclear.** Unassigned nodes pollute cross-project recall.
6. **Code has context.** When editing `/workspace/foo/api.py`, call `memory.recall("api.py decisions", workspace="foo")` — prior constraints often matter more than the current task.

---

## Operational notes

- Auto-capture tailer writes `:Chat` with tags `["auto", role, agent_id]`. You can filter these out when recalling curated knowledge: `memory.recall(query, kind="decision")`.
- Schema migrations live in `/opt/mem-mcp/bootstrap_schema.py` — idempotent, safe to re-run.
- Full raw graph browsable at `http://192.168.1.22:7474` (Neo4j Browser), user `neo4j`, password `cae2026graph`.
