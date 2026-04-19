#!/usr/bin/env bash
# ttyd shells here; waits for llama.cpp to be ready, then drops into claw-code.
set -u

cd /workspace 2>/dev/null || cd "${HOME}"

cat <<'BANNER'
╔══════════════════════════════════════════════════════════════════╗
║                    AGENT WORKBENCH                               ║
║  LLM      : Qwen3.6-35B-A3B (Q4_K_M)   @ localhost:8080/v1       ║
║  Agent    : Claw Code                  ('claw' in PATH)          ║
║  Skills   : OpenClaw gateway           @ localhost:18789         ║
║  Workdir  : /workspace (bind-mounted from host)                  ║
║                                                                  ║
║  Quick commands:                                                 ║
║    claw doctor                  — health check                   ║
║    claw prompt "hello"          — one-shot prompt                ║
║    claw                         — interactive session            ║
║    openclaw status              — openclaw gateway state         ║
║    exit                         — close this terminal tab        ║
╚══════════════════════════════════════════════════════════════════╝
BANNER

echo
printf 'Waiting for llama-server on :8080 '
for i in $(seq 1 120); do
    if curl -fsS -m 1 http://127.0.0.1:8080/health >/dev/null 2>&1; then
        echo ' ready'
        break
    fi
    printf '.'
    sleep 2
done
echo

# Drop into an interactive bash with claw pre-aliased. User can run `claw`
# themselves; we don't auto-launch because `claw doctor` might need a first look.
exec /bin/bash --login
