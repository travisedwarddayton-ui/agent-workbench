#!/usr/bin/env bash
# Workbench boot: (1) download model if absent, (2) seed configs, (3) exec supervisord
set -euo pipefail

log() { printf '[workbench %(%H:%M:%S)T] %s\n' -1 "$*"; }

#── 1. Model download (idempotent, resumable) ────────────────────────
MODEL_PATH="/models/${MODEL_FILE}"
if [[ ! -f "${MODEL_PATH}" ]]; then
    log "Model not found at ${MODEL_PATH} — downloading ${MODEL_REPO}/${MODEL_FILE}"
    log "This is ~22GB; first boot will take a while."
    /opt/venv/bin/hf download \
        "${MODEL_REPO}" "${MODEL_FILE}" \
        --local-dir /models
    log "Model downloaded: $(du -h "${MODEL_PATH}" | cut -f1)"
else
    log "Model present: ${MODEL_PATH} ($(du -h "${MODEL_PATH}" | cut -f1))"
fi

EMBED_PATH="/models/${EMBED_FILE}"
if [[ ! -f "${EMBED_PATH}" ]]; then
    log "Embedding model not found — downloading ${EMBED_REPO}/${EMBED_FILE} (~130MB)"
    /opt/venv/bin/hf download "${EMBED_REPO}" "${EMBED_FILE}" --local-dir /models
    log "Embedding model downloaded: $(du -h "${EMBED_PATH}" | cut -f1)"
else
    log "Embedding model present: ${EMBED_PATH}"
fi

#── Neo4j schema bootstrap (idempotent) ──────────────────────────────
log "Bootstrapping Neo4j schema in DB=${NEO4J_DB} at ${NEO4J_URI}"
if /opt/venv/bin/python /opt/mem-mcp/bootstrap_schema.py; then
    log "Neo4j schema ready"
else
    log "WARN: Neo4j schema bootstrap failed — mem-mcp will retry on first call"
fi

#── 2. Seed per-user configs on first boot ───────────────────────────
if [[ ! -f /home/workbench/.claw/config.toml ]]; then
    log "Seeding claw-code config"
    install -d -o workbench -g workbench /home/workbench/.claw
    install -m 0644 -o workbench -g workbench \
        /opt/workbench-defaults/config/claw-config.toml \
        /home/workbench/.claw/config.toml
fi

if [[ ! -f /home/workbench/.openclaw/config.json ]]; then
    log "Seeding openclaw config"
    install -d -o workbench -g workbench /home/workbench/.openclaw
    install -m 0644 -o workbench -g workbench \
        /opt/workbench-defaults/config/openclaw.json \
        /home/workbench/.openclaw/config.json
fi

chown -R workbench:workbench /home/workbench /workspace

#── 3. GPU sanity ────────────────────────────────────────────────────
if command -v nvidia-smi >/dev/null 2>&1; then
    log "GPU check:"
    nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version \
        --format=csv,noheader || log "nvidia-smi failed (container may lack --gpus all)"
else
    log "WARN: nvidia-smi not present in container"
fi

log "Starting supervisord → llama:8080 openclaw:18789 ttyd:7681"
exec "$@"
