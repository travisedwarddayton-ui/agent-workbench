"""Idempotent FalkorDB schema setup for the workbench memory graph.

Defines:
  - :Workspace root node (required for every other node)
  - :Chat, :Decision, :Task, :Pattern, :Antipattern, :File, :Evidence, :Entity
  - Uniqueness constraints on id (or name for :Entity)
  - Range indexes on created_at + workspace (fast time/space filters)
  - Vector indexes (768-dim cosine) on every embedded label

Safe to re-run. Mirrored by /workspace/SCHEMA.cypher for agents.
"""
from __future__ import annotations

import os
import sys
import time

from falkordb import FalkorDB


FALKORDB_HOST = os.getenv("FALKORDB_HOST", "falkordb")
FALKORDB_PORT = int(os.getenv("FALKORDB_PORT", "6379"))
FALKORDB_GRAPH = os.getenv("FALKORDB_GRAPH", "workbench_memory")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))  # jina-embeddings-v2-base-code


# Labels that have a unique id
UNIQUE_ID_LABELS = [
    "Workspace", "Chat", "Decision", "Task",
    "Pattern", "Antipattern", "File", "Evidence",
]

# :Entity uses name as its natural key
ENTITY_UNIQUE_PROP = ("Entity", "name")

# Labels that carry created_at (epoch ms) — required on every non-Entity node
TIME_LABELS = [
    "Workspace", "Chat", "Decision", "Task",
    "Pattern", "Antipattern", "File", "Evidence",
]

# Labels that carry a workspace property (:Workspace is the workspace itself)
WORKSPACE_INDEXED_LABELS = ["Chat", "Decision", "Task", "Pattern", "File"]

# Labels that carry an embedding (:File has no embedding — path/sha is the key)
VECTOR_LABELS = [
    "Workspace", "Chat", "Decision", "Task",
    "Pattern", "Antipattern", "Evidence",
]


def _try(graph, name, fn):
    """Run a schema op, tolerating 'already exists' and 'unsupported' errors."""
    try:
        fn()
        print(f"[schema] {name} ✓")
        return True
    except Exception as e:
        msg = str(e).lower()
        if "already" in msg or "exists" in msg:
            print(f"[schema] {name} (already exists)")
            return True
        # Uniqueness constraints may be unsupported on some FalkorDB builds; warn, don't fail.
        print(f"[schema] {name} SKIPPED: {e}", file=sys.stderr)
        return False


def main() -> int:
    db = FalkorDB(host=FALKORDB_HOST, port=FALKORDB_PORT)

    # Wait for FalkorDB
    for attempt in range(30):
        try:
            db.connection.ping()
            break
        except Exception as e:
            if attempt == 29:
                print(f"falkordb unreachable after 30 tries: {e}", file=sys.stderr)
                return 1
            time.sleep(1)

    graph = db.select_graph(FALKORDB_GRAPH)

    # Ensure the graph key exists by issuing a trivial query
    graph.query("RETURN 1")

    # Uniqueness constraints on id
    for label in UNIQUE_ID_LABELS:
        _try(
            graph, f"unique {label}.id",
            lambda lbl=label: graph.create_node_unique_constraint("id", lbl),
        )

    # :Entity uses name
    lbl, prop = ENTITY_UNIQUE_PROP
    _try(
        graph, f"unique {lbl}.{prop}",
        lambda: graph.create_node_unique_constraint(prop, lbl),
    )

    # Range indexes on created_at
    for label in TIME_LABELS:
        _try(
            graph, f"range {label}.created_at",
            lambda lbl=label: graph.query(
                f"CREATE INDEX FOR (n:{lbl}) ON (n.created_at)"
            ),
        )

    # Range indexes on workspace
    for label in WORKSPACE_INDEXED_LABELS:
        _try(
            graph, f"range {label}.workspace",
            lambda lbl=label: graph.query(
                f"CREATE INDEX FOR (n:{lbl}) ON (n.workspace)"
            ),
        )

    # Vector indexes — 768-dim cosine for Jina Code v2
    for label in VECTOR_LABELS:
        _try(
            graph, f"vector {label}.embedding",
            lambda lbl=label: graph.query(
                f"CREATE VECTOR INDEX FOR (n:{lbl}) ON (n.embedding) "
                f"OPTIONS {{dimension: {EMBED_DIM}, similarityFunction: 'cosine'}}"
            ),
        )

    print(f"[schema] graph={FALKORDB_GRAPH} ready at {FALKORDB_HOST}:{FALKORDB_PORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
