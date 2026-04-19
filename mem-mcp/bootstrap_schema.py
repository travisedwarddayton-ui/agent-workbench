"""Idempotent Neo4j schema setup for the workbench memory graph.

Defines:
  - :Workspace root node (required for every other node)
  - :Chat, :Decision, :Task, :Pattern, :Antipattern, :File, :Evidence, :Entity
  - Uniqueness constraints on id (or name for :Entity)
  - Range indexes on created_at + workspace (fast time/space filters)
  - Vector indexes (768-dim cosine) on every embedded label

Safe to re-run. Corresponds line-for-line to /workspace/SCHEMA.cypher.
"""
from __future__ import annotations

import os
import sys
import time

from neo4j import GraphDatabase


NEO4J_URI = os.getenv("NEO4J_URI", "bolt://172.22.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "cae2026graph")
NEO4J_DB = os.getenv("NEO4J_DB", "neo4j")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))  # jina-embeddings-v2-base-code


# Node labels that have a unique id
ID_CONSTRAINTS = [
    ("workspace_id",   "Workspace"),
    ("chat_id",        "Chat"),
    ("decision_id",    "Decision"),
    ("task_id",        "Task"),
    ("pattern_id",     "Pattern"),
    ("antipattern_id", "Antipattern"),
    ("file_id",        "File"),
    ("evidence_id",    "Evidence"),
]

# :Entity uses name as its natural key
ENTITY_CONSTRAINT = ("entity_name", "Entity", "name")

# Labels that carry created_at (epoch ms) — required on every non-Entity node
TIME_INDEXES = [
    ("workspace_created",   "Workspace"),
    ("chat_created",        "Chat"),
    ("decision_created",    "Decision"),
    ("task_created",        "Task"),
    ("pattern_created",     "Pattern"),
    ("antipattern_created", "Antipattern"),
    ("file_created",        "File"),
    ("evidence_created",    "Evidence"),
]

# Labels that carry a workspace property (not :Workspace itself — it IS the workspace)
WORKSPACE_INDEXES = [
    ("chat_workspace",     "Chat"),
    ("decision_workspace", "Decision"),
    ("task_workspace",     "Task"),
    ("pattern_workspace",  "Pattern"),
    ("file_workspace",     "File"),
]

# Labels that carry an embedding (:File has no embedding — path/sha is the key)
VECTOR_INDEXES = [
    ("workspace_embedding",   "Workspace"),
    ("chat_embedding",        "Chat"),
    ("decision_embedding",    "Decision"),
    ("task_embedding",        "Task"),
    ("pattern_embedding",     "Pattern"),
    ("antipattern_embedding", "Antipattern"),
    ("evidence_embedding",    "Evidence"),
]


def main() -> int:
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    # Wait for Neo4j to accept connections
    for attempt in range(30):
        try:
            with driver.session(database="system") as s:
                s.run("SHOW DATABASES").consume()
            break
        except Exception as e:
            if attempt == 29:
                print(f"neo4j unreachable after 30 tries: {e}", file=sys.stderr)
                return 1
            time.sleep(1)

    # Optional: CREATE DATABASE (Enterprise only; Community ignores this)
    if NEO4J_DB != "neo4j":
        try:
            with driver.session(database="system") as s:
                s.run(f"CREATE DATABASE {NEO4J_DB} IF NOT EXISTS WAIT").consume()
            print(f"[schema] database {NEO4J_DB} ready")
        except Exception as e:
            if "UnsupportedAdministrationCommand" in str(e):
                print(
                    f"[schema] Community edition: cannot CREATE DATABASE {NEO4J_DB}, "
                    f"using default `neo4j`",
                    file=sys.stderr,
                )
                return 2
            raise
    else:
        print("[schema] using default database `neo4j` (Community-compatible)")

    total = 0
    with driver.session(database=NEO4J_DB) as s:
        # Uniqueness on id
        for name, label in ID_CONSTRAINTS:
            s.run(
                f"CREATE CONSTRAINT {name} IF NOT EXISTS "
                f"FOR (n:{label}) REQUIRE n.id IS UNIQUE"
            ).consume()
            total += 1

        # Entity uses name
        name, label, prop = ENTITY_CONSTRAINT
        s.run(
            f"CREATE CONSTRAINT {name} IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
        ).consume()
        total += 1

        # Time indexes (every node must have created_at, so indexing it pays off)
        for name, label in TIME_INDEXES:
            s.run(
                f"CREATE INDEX {name} IF NOT EXISTS FOR (n:{label}) ON (n.created_at)"
            ).consume()
            total += 1

        # Workspace property index (used to filter recall per project)
        for name, label in WORKSPACE_INDEXES:
            s.run(
                f"CREATE INDEX {name} IF NOT EXISTS FOR (n:{label}) ON (n.workspace)"
            ).consume()
            total += 1

        # Vector indexes — 768-dim cosine for Jina Code v2
        for name, label in VECTOR_INDEXES:
            s.run(
                f"""
                CREATE VECTOR INDEX {name} IF NOT EXISTS
                FOR (n:{label}) ON (n.embedding)
                OPTIONS {{indexConfig: {{
                  `vector.dimensions`: {EMBED_DIM},
                  `vector.similarity_function`: 'cosine'
                }}}}
                """
            ).consume()
            total += 1

    print(f"[schema] {total} constraints + indexes ensured (idempotent)")
    driver.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
