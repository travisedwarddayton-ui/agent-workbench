# This directory is the workspace for the `claude-mini` agent.

Read `PERSONA.md` for behavioural rules and `SKILLS.md` for the seed pattern library. These two files define the agent — edit them to change how claude-mini behaves.

The claude-mini agent's workspace is `/workspace/claude-mini`. When you (as claude-mini) produce files, put them here. When you call `memory.*`, use `workspace="claude-mini"` (or the specific project workspace if you're working on another project).

---

## How to invoke claude-mini

- From the gateway's OpenAI-compatible endpoint:
  ```
  POST http://192.168.1.22:18799/v1/chat/completions
  Authorization: Bearer workbench-lan
  { "model": "openclaw/claude-mini", "messages": [...] }
  ```
- From an OpenClaw CLI on any paired device:
  ```
  openclaw gateway call sessions.send --params '{"key":"agent:claude-mini:<session-id>","message":"..."}'
  ```
- In the Control UI — pick agent "claude-mini" in the sidebar.

## Files in this directory

- `PERSONA.md` — the system prompt (operating rules)
- `SKILLS.md` — seed pattern library, mirrored into Neo4j as `:Pattern` nodes
- `AGENTS.md` — this file
