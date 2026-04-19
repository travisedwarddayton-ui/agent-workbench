// Workbench memory schema — Neo4j 5 Community. Idempotent.
// Mirror of /opt/mem-mcp/bootstrap_schema.py. Run either one.
// All embedding dimensions: 768 (jina-embeddings-v2-base-code), cosine similarity.

// ── Uniqueness constraints ────────────────────────────────────────────
CREATE CONSTRAINT workspace_id   IF NOT EXISTS FOR (w:Workspace)   REQUIRE w.id IS UNIQUE;
CREATE CONSTRAINT chat_id        IF NOT EXISTS FOR (c:Chat)        REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT decision_id    IF NOT EXISTS FOR (d:Decision)    REQUIRE d.id IS UNIQUE;
CREATE CONSTRAINT task_id        IF NOT EXISTS FOR (t:Task)        REQUIRE t.id IS UNIQUE;
CREATE CONSTRAINT pattern_id     IF NOT EXISTS FOR (p:Pattern)     REQUIRE p.id IS UNIQUE;
CREATE CONSTRAINT antipattern_id IF NOT EXISTS FOR (a:Antipattern) REQUIRE a.id IS UNIQUE;
CREATE CONSTRAINT file_id        IF NOT EXISTS FOR (f:File)        REQUIRE f.id IS UNIQUE;
CREATE CONSTRAINT evidence_id    IF NOT EXISTS FOR (e:Evidence)    REQUIRE e.id IS UNIQUE;
CREATE CONSTRAINT entity_name    IF NOT EXISTS FOR (e:Entity)      REQUIRE e.name IS UNIQUE;

// ── Range indexes on time + workspace (every node has both) ──────────
CREATE INDEX workspace_created   IF NOT EXISTS FOR (w:Workspace)   ON (w.created_at);
CREATE INDEX chat_created        IF NOT EXISTS FOR (c:Chat)        ON (c.created_at);
CREATE INDEX decision_created    IF NOT EXISTS FOR (d:Decision)    ON (d.created_at);
CREATE INDEX task_created        IF NOT EXISTS FOR (t:Task)        ON (t.created_at);
CREATE INDEX pattern_created     IF NOT EXISTS FOR (p:Pattern)     ON (p.created_at);
CREATE INDEX antipattern_created IF NOT EXISTS FOR (a:Antipattern) ON (a.created_at);
CREATE INDEX file_created        IF NOT EXISTS FOR (f:File)        ON (f.created_at);
CREATE INDEX evidence_created    IF NOT EXISTS FOR (e:Evidence)    ON (e.created_at);

CREATE INDEX chat_workspace      IF NOT EXISTS FOR (c:Chat)        ON (c.workspace);
CREATE INDEX decision_workspace  IF NOT EXISTS FOR (d:Decision)    ON (d.workspace);
CREATE INDEX task_workspace      IF NOT EXISTS FOR (t:Task)        ON (t.workspace);
CREATE INDEX pattern_workspace   IF NOT EXISTS FOR (p:Pattern)     ON (p.workspace);
CREATE INDEX file_workspace      IF NOT EXISTS FOR (f:File)        ON (f.workspace);

// ── Vector indexes (768-dim, cosine) ──────────────────────────────────
CREATE VECTOR INDEX workspace_embedding IF NOT EXISTS
FOR (n:Workspace) ON (n.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}};

CREATE VECTOR INDEX chat_embedding IF NOT EXISTS
FOR (n:Chat) ON (n.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}};

CREATE VECTOR INDEX decision_embedding IF NOT EXISTS
FOR (n:Decision) ON (n.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}};

CREATE VECTOR INDEX task_embedding IF NOT EXISTS
FOR (n:Task) ON (n.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}};

CREATE VECTOR INDEX pattern_embedding IF NOT EXISTS
FOR (n:Pattern) ON (n.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}};

CREATE VECTOR INDEX antipattern_embedding IF NOT EXISTS
FOR (n:Antipattern) ON (n.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}};

CREATE VECTOR INDEX evidence_embedding IF NOT EXISTS
FOR (n:Evidence) ON (n.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}};
