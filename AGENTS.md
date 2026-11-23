# Mini-Agent — project memory

Local tool-calling agent built from scratch (no frameworks) to learn how agents work.
This file is the handoff note for the next session. Read it first.

Last updated: 2026-11-23 (end of Milestone 6)

## Environment

| Item | Value |
| --- | --- |
| Project | `D:\AI\mini-agent` (git repo, one commit: `b155b0e`) |
| Interpreter | `D:\AI\.venv-mini-agent\Scripts\python.exe` |
| Model server | llama-server at `http://127.0.0.1:8080/v1` |
| Model | `ggml-org/Qwen3-1.7B-GGUF:Q4_K_M` (only model available locally) |
| Workspace sandbox | `D:\AI\mini-agent\workspace` (override: `MINI_AGENT_WORKSPACE`) |
| Logs | `logs/agent.log` (DEBUG), console INFO (override: `LOG_LEVEL`) |
| Docs | `D:\AI\mini-agent-progress-milestone5-6.md` |

Shell is PowerShell. Quoting rules that bite: `\"` is **not** an escape inside
PowerShell double quotes — use single quotes around `python -c` code, or a script file.
Bare `cd` goes to `$HOME`, not the project.

## Architecture

```
main.py
  └── Agent (app/agent.py)                 loop, limits, logging, empty-answer nudge
        ├── LLMClient (app/llm_client.py)  OpenAI SDK -> local llama-server
        └── execute_tool (app/tools/registry.py)     THE execution boundary
              ├── validation: required / unexpected / type / enum
              ├── timeout: daemon thread + join(timeout)
              ├── error capture -> always returns a string, never raises
              └── ToolSpec(schema, function, timeout) in TOOLS registry
                    ├── calculator        app/tools/calculator.py
                    ├── read_file         app/tools/file_reader.py
                    ├── write_file        app/tools/file_writer.py
                    ├── csv_summary       app/tools/csv_summary.py
                    ├── current_datetime  app/tools/datetime_tool.py
                    └── date_add          app/tools/datetime_tool.py
```

Core principle: **the LLM proposes an action; Python decides whether it executes.**

## Conventions / rules for this project

1. Never replace the architecture with a framework (LangChain etc. comes later).
2. One step at a time; explain the why, then implement, then test.
3. Every tool call goes through `execute_tool`; the agent holds no tool logic.
4. Every new tool = schema in `app/tools/schemas.py` + function + one `register_tool(...)` line.
5. Tests use a scripted `FakeLLM` (`test_helpers.py`) so they never need the model.
6. Test files are plain scripts (`run_tests([...])`), not pytest.
7. File tools must resolve paths via `app/tools/workspace.py`.

## Status: Milestone 5 and 6 complete

| Suite | Result |
| --- | --- |
| `test_registry.py` | 10/10 |
| `test_agent.py` | 14/14 |
| `test_multi_tool.py` | 16/16 |

```powershell
cd D:\AI\mini-agent
python test_registry.py; python test_agent.py; python test_multi_tool.py
python main.py                                   # calculator
python main.py "What is the total revenue in sales.csv?"
python main.py "What is today's date, and what is 12 * 12?"
```

Agent limits (defaults in `Agent.__init__`): `max_steps=6`, `max_tool_calls=8`,
`max_calls_per_step=4`, `max_repeats=2`, tool timeout 10 s, result cap 4000 chars.

## Known issues / gotchas

1. **Qwen3-1.7B cannot order dependent tool calls.** For "read sales.csv, total the
   revenue, write a report" it emits all three calls in one step and fabricates the
   number in the file. Scripted test proves the orchestration is correct. Do not "fix"
   this by weakening the tests; a 4B+ model or a planner (Milestone 9) is the real answer.
2. `zoneinfo` on Windows needs the `tzdata` package (already installed in the venv).
3. The tool timeout abandons a daemon thread; it does not kill a stuck C call.
4. Validation is basic: no `minimum`, `pattern`, nested objects, `additionalProperties`.
5. Validation errors are returned to the LLM as text — the model may retry the same bad
   call until `max_repeats` blocks it.
6. Console shows `×` as `?`/`�` on the default codepage; cosmetic only.

## Next: Milestone 7 — Agent State & Memory

Goal: conversation state, persistence, memory. Keep `Agent.run()` as the entry point;
state should be passed in, not hidden in globals.

Planned steps (not started):

| Step | Feature | Sketch |
| --- | --- | --- |
| 7.1 | Conversation state object | `app/state.py` with a `Conversation` dataclass: `session_id`, `messages`, `created_at`, counters. `Agent.run(user_input, conversation=None)` |
| 7.2 | Persistence | save/load JSON under `sessions/<id>.json`; atomic write (temp file + replace); survive restart |
| 7.3 | Short-term memory | window the message history (last N turns or char budget) while keeping the system prompt and the current tool-call/result pairs intact |
| 7.4 | Long-term memory | decide: model-driven (`remember` / `recall` tools) vs deterministic (append facts to `memory.md`) — **open question for the user** |
| 7.5 | CLI | REPL or `--session <id>` flag; `/history`, `/new`, `/exit`; print the session id |
| 7.6 | Tests | persistence round-trip, history windowing, memory recall, tool-call pairing survives windowing |

Design warnings to remember:
- Never split an assistant `tool_calls` message from its `role: "tool"` replies — the
  API rejects the request. Windowing must operate on whole turns.
- Do not let memory grow unbounded; decide a cap and a compaction rule early.
- Keep memory content plain text/JSON so it stays inspectable while learning.
