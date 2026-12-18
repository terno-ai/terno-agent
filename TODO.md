# Terno Agent: to-do

Compared: Claude Code 2.1.337 (CC), Codex 0.174.0, terno_agent `main` (7 Dec 2026).
✅ has it · 🟡 partly · ❌ missing

## 1. To build in terno (CC and Codex both have it)

| # | To do | CC | Codex | Terno |
|---|---|---|---|---|
| 1 | [ ] Type a message while the agent is working | ✅ | ✅ | ❌ |
| 2 | [ ] Esc stops the turn, keeps the conversation | ✅ | ✅ | 🟡 |
| 3 | [ ] Project instructions file (`AGENTS.md`) + `/init` | ✅ | ✅ | ❌ |
| 4 | [ ] Save and resume sessions (`--resume`, `--continue`, `/fork`) | ✅ | ✅ | 🟡 |
| 5 | [ ] Slash commands: `/model`, `/compact`, `/status`, `/permissions`, `/mcp`, `/help` | ✅ | ✅ | 🟡 |
| 6 | [ ] Your own slash commands from `.terno/commands/*.md` | ✅ | 🟡 | ❌ |
| 7 | [ ] Switch model mid-session | ✅ | ✅ | ❌ |
| 8 | [ ] **Command rules engine** (details below) | ✅ | ✅ | 🟡 |
| 9 | [ ] **AI reviewer for risky actions** (details below) | ✅ | ✅ | ❌ |
| 10 | [ ] Switch permission mode mid-session (default, accept edits, plan, bypass) | ✅ | ✅ | 🟡 |
| 11 | [ ] Ask for more permission when the sandbox blocks a command | ✅ | ✅ | ❌ |
| 12 | [ ] OS sandbox for local mode (Seatbelt, bubblewrap) with network allow-list | ✅ | ✅ | 🟡 |
| 13 | [ ] Diff of what changed in a turn, plus `/diff` | ✅ | ✅ | ❌ |
| 14 | [ ] File checkpoints and `/rewind` | ✅ | 🟡 | ❌ |
| 15 | [ ] Several edits or files in one call (`multi_edit` / `apply_patch`) | 🟡 | ✅ | 🟡 |
| 16 | [ ] Refuse edits to files not read (or changed since read) | ✅ | 🟡 | ❌ |
| 17 | [ ] Load the user's shell aliases and PATH | ✅ | ✅ | ❌ |
| 18 | [ ] Git branch and status in context | ✅ | ✅ | ❌ |
| 19 | [ ] Git worktrees (`--worktree`, isolated subagents) | ✅ | ✅ | ❌ |
| 20 | [ ] Agent can open image files from disk | ✅ | ✅ | 🟡 |
| 21 | [ ] Plan mode (read-only, approve the plan before edits) | ✅ | ✅ | ❌ |
| 22 | [ ] `/review` of a diff or branch | ✅ | ✅ | ❌ |
| 23 | [ ] Hooks in settings that run shell commands, with more events | ✅ | ✅ | 🟡 |
| 24 | [ ] Your own subagents from `.terno/agents/*.md` | ✅ | ✅ | ❌ |
| 25 | [ ] Background subagents you can message, wait on and close | ✅ | ✅ | 🟡 |
| 26 | [ ] Plugins (`plugin.json`, install from git or a marketplace) | ✅ | ✅ | ❌ |
| 27 | [ ] Scripted mode with JSON output (`terno ask --output-format json`) | ✅ | ✅ | 🟡 |
| 28 | [ ] Run as an MCP server (`terno mcp serve`) | ✅ | ✅ | ❌ |
| 29 | [ ] OpenTelemetry metrics and traces | ✅ | ✅ | ❌ |
| 30 | [ ] Desktop notifications and a custom status line | ✅ | ✅ | ❌ |

### Command rules engine (#8)

- **Codex** (`execpolicy/`): rule files written in Starlark.
  `prefix_rule(pattern=["git", ["push", "reset"]], decision="prompt", justification="…")`.
  Decisions are allow, prompt or forbidden. Each rule has `match` and `not_match`
  examples that are checked when the rules load. `host_executable()` pins which
  binary paths a rule covers. Commands are normalised before matching. `codex execpolicy check` tests a command against the rules.
- **CC**: `permissions.allow / ask / deny` in settings files, such as `Bash(git push:*)` or
  `Read(./secrets/**)`. Chained commands are split and each part is checked. Deny beats ask, ask beats allow.
- **Terno now**: allow all, allow list or ask (`core/permissions.py`).
- **To do**:
  - [ ] Prefix rules with allow, ask and deny, and a justification shown to the user and the model
  - [ ] Load rules from user, project and local settings
  - [ ] Split chains (`&&`, `;`, `|`) and normalise commands before matching
  - [ ] Example tests inside each rule, plus a `terno rules check <cmd>` command

### AI reviewer (#9)

- **Codex** (`core/src/guardian/`): before a risky action is approved, a separate
  model session reviews it, with a budget and the conversation context, and
  allows or denies it. It can also run in a shadow mode that only logs its decisions.
- **CC**: auto mode. A classifier model checks each action against the user's
  intent and safety rules, so routine work needs no prompts and risky actions are
  blocked or sent to the user.
- **Terno now**: none.
- **To do**:
  - [ ] An auto-approve mode: a small, cheap model judges each tool call that the rules leave unsettled
  - [ ] Input: the user's request, recent context, the tool call. Output: allow, deny or ask the user, with a reason
  - [ ] Deny rules always win; the reviewer never overrides them
  - [ ] Shadow mode (log only) for tuning; log every decision

## 2. Already in terno: how the three compare

| Feature | CC | Codex | Terno | Gap to close |
|---|---|---|---|---|
| History compaction | automatic, `/compact`, PreCompact hook | automatic inline, plus server-side compaction | automatic, before each model call (`core/compaction.py`) | add `/compact` and a pre-compact hook |
| Task / todo list | task tools | plan tool | `tools/tasks.py` | show it live in the chat |
| Subagents | background agents, messaging, teams | spawn, send input, wait, close | one-shot: returns its final answer (`tools/subagent.py`) | #24, #25 |
| MCP client | ✅ | ✅ | `mcp/` | – |
| Skills | ✅ | ✅ | `skills/` | – |
| Deferred tool loading (tool search) | ✅ | ✅ | `tools/tool_search.py` | – |
| Ask the user (multiple choice) | ✅ | ✅ | `tools/ask_user.py` | – |
| Background commands | background shell, Monitor tool | `unified_exec` keeps terminals open | `tools/background.py`, `tools/monitor.py` | interactive terminal (see section 3) |
| Parallel tool calls | ✅ | ✅ | `core/parallel.py` | – |
| Web search and fetch | hosted search, WebFetch | hosted search | DuckDuckGo HTML scrape, `web_fetch` (`tools/web.py`) | use the model provider's own search when available |
| Long-term memory | MEMORY.md memory files | `memories/` | memory files plus embedding search (`memory/`, `rag/`) | – (terno is ahead) |
| Scheduled tasks | cron, `/loop`, cloud schedules | not found | daily/weekly presets that email the result (`tools/schedules.py`) | – |
| Sandbox | OS sandbox | OS sandbox | Docker, or local without isolation | #12 |
| Permissions | rules, modes, auto mode | rules, modes, guardian | 3 modes | #8, #9, #10 |
| Python code runner | ❌ | ❌ | `tools/code_exec.py` (keeps state between runs) | – (terno only) |
| SDK | Agent SDK | TypeScript and Python SDK | Python SDK (`sdk.py`) | – |

## 3. Important features in only one of them (optional)

| Feature | In | Worth it for terno? |
|---|---|---|
| Code intelligence through language servers (go to definition, errors) | CC | yes |
| Jupyter notebook editing | CC | maybe |
| Output styles (change how the agent writes) | CC | maybe |
| Browser and computer control | CC | later |
| Agent teams (several agents messaging each other) | CC | later |
| Remote control from phone or web | CC | later |
| Interactive terminal the agent keeps typing into | Codex | yes |
| Local models (Ollama, LM Studio) | Codex | yes |
| Cloud tasks (run a job remotely) | Codex | later |
| Voice conversations | Codex | no |

## 4. SDK improvements

| # | To do | Priority | Status |
|---|---|---|---|
| 31 | [ ] **Async agent loop** — add `async def run()`, `AsyncLLMClient` protocol, and `async for event in agent.stream(task)` for async frameworks (FastAPI, Django). Currently `BaseAgent.run()` blocks the thread for the entire multi-turn run. | medium | ❌ |
| 32 | [ ] **Grouped config objects** — `TernoAgent.__init__` has 38 kwargs and `_build_config` manually copies every field. Group into sub-configs (`MemoryConfig`, `SandboxConfig`, `PermissionConfig`, `CompactionConfig`) and use `dataclasses.replace()`. | medium | ❌ |
| 33 | [ ] **Cost/budget controls** — `UsageMeter` tracks token usage but nothing enforces limits. Add max tokens/cost/calls per run, `BudgetExceededError`, and warning thresholds (e.g. 80%) to prevent runaway agent loops. | medium | ❌ |
| 34 | [ ] **Structured observability** — no tracing beyond `on_event`. Add optional OpenTelemetry spans for LLM calls and tool executions, per-tool timing (`elapsed_ms` in `ToolResultEvent`), cost estimation, and latency tracking. Keep OTel as optional dependency. | medium | ❌ |
| 35 | [ ] **Reuse thread pool** — `base.py` creates a new `ThreadPoolExecutor` per parallel tool batch. Create one per `BaseAgent` instance, reuse across groups, shut down in `close()`. | low | ❌ |
