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

#── FalkorDB schema bootstrap (idempotent) ───────────────────────────
log "Bootstrapping FalkorDB schema in graph=${FALKORDB_GRAPH} at ${FALKORDB_HOST}:${FALKORDB_PORT}"
if /opt/venv/bin/python /opt/mem-mcp/bootstrap_schema.py; then
    log "FalkorDB schema ready"
else
    log "WARN: FalkorDB schema bootstrap failed — mem-mcp will retry on first call"
fi

#── DuckDB ledger directory (mem-mcp lazy-inits the file itself) ──────
install -d -o workbench -g workbench "$(dirname "${DUCKDB_PATH}")"
log "DuckDB ledger path: ${DUCKDB_PATH}"

#── 2. Seed per-user configs on first boot ───────────────────────────
if [[ ! -f /home/workbench/.claw/config.toml ]]; then
    log "Seeding claw-code config"
    install -d -o workbench -g workbench /home/workbench/.claw
    install -m 0644 -o workbench -g workbench \
        /opt/workbench-defaults/config/claw-config.toml \
        /home/workbench/.claw/config.toml
fi

#── Seed OpenClaw gateway config if incomplete ────────────────────────
# OpenClaw's gateway occasionally rewrites openclaw.json to a minimal
# default on startup, losing our MCP servers / agents list / model
# provider config. Re-seed from openclaw-seed.json every boot; the seed
# inlines PERSONA.md as each agent's systemPromptOverride so the
# persona travels with the config.
#
# Idempotent: if our MCP servers are already registered we skip.
OC_CFG=/home/workbench/.openclaw/.openclaw/openclaw.json
SEED=/opt/workbench-defaults/config/openclaw-seed.json
PERSONA=/opt/workbench-defaults/PERSONA.md
if [[ -f "${SEED}" ]] && {
    [[ ! -f "${OC_CFG}" ]] || \
    ! /opt/venv/bin/python -c "import json,sys; d=json.load(open('${OC_CFG}')); sys.exit(0 if d.get('mcp',{}).get('servers',{}).get('memory') else 1)" 2>/dev/null
}; then
    log "Seeding openclaw gateway config (MCP servers + agents + persona)"
    install -d -o workbench -g workbench "$(dirname "${OC_CFG}")"
    /opt/venv/bin/python - <<PY
import json
from pathlib import Path
seed = json.loads(Path("${SEED}").read_text())
persona = Path("${PERSONA}").read_text() if Path("${PERSONA}").exists() else ""
for a in seed.get("agents", {}).get("list", []):
    a.pop("systemPromptFile", None)
    a["systemPromptOverride"] = persona
Path("${OC_CFG}").write_text(json.dumps(seed, indent=2))
PY
    chown workbench:workbench "${OC_CFG}"
    chmod 600 "${OC_CFG}"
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

log "Starting supervisord → llama:8082 thinking-proxy:8080 openclaw:18789 ttyd:7681"
exec "$@"
