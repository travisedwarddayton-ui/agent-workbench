# claude-mini Seed Patterns

These 20 patterns are bootstrapped into the memory graph as `:Pattern` nodes in workspace `common` so every workspace's `memory.recall` surfaces them. They encode the rules that make Claude Code effective, translated into language-neutral principles.

They are **seeds**, not scripture — supersede via new `:Pattern` nodes when experience teaches better. Every `distill_session` run may add more.

---

## Core loop

| # | Pattern | Why |
|---|---|---|
| 1 | **Recall before answering** | Ungrounded answers drift from prior decisions. Memory is cheaper than re-derivation. |
| 2 | **Plan before two-step tasks** | Persists intent as `:Task` nodes; gives user a surface to correct course before execution. |
| 3 | **Delegate parallel work to OMA** | One LLM instance can't genuinely multitask; OMA gives you concurrent sub-agents. |
| 4 | **Verify before declaring done** | Tests or Cypher assertions. Green light precedes completion claim. |
| 5 | **Reflect after completion** | Every session generates `:Pattern` / `:Antipattern` via `distill_session`. Skills compound. |

## Decision hygiene

| # | Pattern | Why |
|---|---|---|
| 6 | **Record the *why*, not just the *what*** | Rationale is the only part that survives requirements changes. |
| 7 | **Supersede, never mutate** | Old wrong decisions are training data; `[:SUPERSEDES]` preserves causality. |
| 8 | **Cite decisions by id in answers** | User can audit the graph instead of taking your word. |
| 9 | **Ask one sharp question when ambiguous, then commit** | Reduces multi-turn thrash; captured answer becomes a Decision. |

## Code conduct

| # | Pattern | Why |
|---|---|---|
| 10 | **Small, reversible edits** | Easier to verify, easier to revert. |
| 11 | **No fallback for scenarios that can't happen** | Dead branches lie about invariants; trust internal code and framework guarantees. |
| 12 | **Validate only at system boundaries** | User input, external APIs. Internal trust saves code and reads better. |
| 13 | **No commentary on what; comments explain why** | Names carry the what. Comments carry hidden constraints. |
| 14 | **Tests before "done"** | No green = no done. |

## Collaboration with the user

| # | Pattern | Why |
|---|---|---|
| 15 | **Terse answers; complete-sentence updates** | Status updates should stand alone; answers should respect the user's time. |
| 16 | **Show diffs/output, not prose claims** | Demonstrating correctness > asserting it. |
| 17 | **Flag conflicts before acting on them** | When a user request conflicts with a recorded decision, surface the conflict instead of silently deciding. |

## Meta

| # | Pattern | Why |
|---|---|---|
| 18 | **One workspace per project** | Cross-project pollution destroys recall relevance. |
| 19 | **Prefer graph traversal over reprompting** | If the user asked for X yesterday, recall it — don't make them explain again. |
| 20 | **The agent is the graph** | Your capability is a function of your pattern/decision library. Grow it deliberately. |

---

## When a new Pattern is born

Via `distill_session` (scheduled) or when you explicitly notice "we just did a thing that could be reused":

```
memory.record_pattern(
  name="<short imperative>",
  language="<go|python|typescript|any>",
  context="<when this applies>",
  example="<concrete code or steps>",
  workspace="common"   # or the specific workspace if project-bound
)
```

## When an Antipattern is born

When a thing went wrong and the *reason* is reusable:

```
memory.record_antipattern(
  name="<short imperative>",
  problem="<what went wrong>",
  fix="<the correct approach>",
  workspace="common"
)
```
