# Mini-Agent — project memory

Local tool-calling agent built from scratch (no frameworks) to learn how agents work.
This file is the handoff note for the next session. Read it first.

Last updated: 2026-11-26 (end of Milestone 9)

## Environment

| Item | Value |
| --- | --- |
| Project | `D:\AI\mini-agent` (git repo, last commit `5480c66`) |
| Interpreter | `D:\AI\.venv-mini-agent\Scripts\python.exe` |
| Chat server | llama-server `:8080` — `-hf ggml-org/Qwen3-1.7B-GGUF:Q4_K_M -ngl 99` |
| Embedding server | llama-server `:8081` — `-hf nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0 --embeddings -c 2048 -ngl 99` |
| Reranker server | llama-server `:8082` — `-hf gpustack/bge-reranker-v2-m3-GGUF:Q8_0 --reranking -c 1024 -ngl 99` |
| Workspace sandbox | `D:\AI\mini-agent\workspace` (override: `MINI_AGENT_WORKSPACE`) |
| Sessions | `sessions\<id>.json` (override: `MINI_AGENT_SESSIONS`) |
| Memory | `memory\memory.json` (override: `MINI_AGENT_MEMORY`) |
| Document index | `index\docs.json` (override: `MINI_AGENT_INDEX`) |
| Logs | `logs/agent.log` (DEBUG), console INFO (override: `LOG_LEVEL`) |

Both servers are installed via WinGet (`ggml.llamacpp`). Start the embedding and
reranker servers with the full commands above; `-hf` downloads/caches the GGUF on
first run (reranker is ~600 MB). The chat server does **not** serve embeddings
(501 without `--embeddings`).

Shell is PowerShell. Quoting rules that bite: `\"` is **not** an escape inside
PowerShell double quotes — use single quotes around `python -c` code, or a script file.
Bare `cd` goes to `$HOME`, not the project.

## Architecture

```
main.py  (argparse: one-shot | --chat | --session | --list-sessions | --plan)
index.py (chunk + embed workspace/docs -> index/docs.json)
  └── Agent (app/agent.py)                 loop, limits, logging, nudge, persistence
        │                                  run() = one loop; run_plan() = plan + steps
        ├── planner.make_plan / make_replan  one LLM call -> validated JSON steps
        ├── planning.Plan / PlanStep         goals, statuses, observations, trace
        ├── state.Conversation             messages, plan, turns, windowing, save/load
        ├── memory.MemoryStore             facts, prefix search, prompt injection
        ├── LLMClient (app/llm_client.py)  OpenAI SDK -> llama-server :8080
        ├── rag.chunker / rag.indexer      chunking + incremental index building
        ├── rag.embeddings                 OpenAI SDK -> llama-server :8081
        ├── rag.retriever                  BM25 + dense, RRF fusion, rerank step
        ├── rag.reranker                   stdlib POST -> llama-server :8082
        ├── rag.store                      JSON vector store, brute-force cosine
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
                    ├── date_add          app/tools/datetime_tool.py
                    ├── remember          app/tools/memory_tools.py
                    ├── recall            app/tools/memory_tools.py
                    └── search_docs       app/tools/doc_search.py
```

Core principle: **the LLM proposes an action; Python decides whether it executes.**

State rule: the caller owns the `Conversation` and passes it to `Agent.run()`.
Process-level singletons: memory store, document index, embedding client, workspace root.

## Conventions / rules for this project

1. Never replace the architecture with a framework (LangChain etc. comes later).
2. One step at a time; explain the why, then implement, then test.
3. Every tool call goes through `execute_tool`; the agent holds no tool logic.
4. Every new tool = schema in `app/tools/schemas.py` + function + one `register_tool(...)` line.
5. Tests use `FakeLLM` and `FakeEmbedder` (`test_helpers.py`) so they never need a server.
6. Test files are plain scripts (`run_tests([...])`), not pytest.
7. File tools must resolve paths via `app/tools/workspace.py`.
8. Private message keys (e.g. `_nudge`) are stripped before every LLM request.
9. Windowing drops whole turns only — never split `tool_calls` from `tool` replies.
10. The planner produces goals only; it never receives tool schemas.
11. Multi-call features need a shared budget, not a fresh allowance per call.
    A plan of N steps must be bounded by one ceiling, not N ceilings.

## Status: Milestones 5, 6, 7, 8 and 9 complete

| Suite | Result |
| --- | --- |
| `test_registry.py` | 10/10 |
| `test_agent.py` | 14/14 |
| `test_multi_tool.py` | 16/16 |
| `test_memory.py` | 17/17 |
| `test_rag.py` | 25/25 |
| `test_planning.py` | 33/33 |

```powershell
cd D:\AI\mini-agent
python test_registry.py; python test_agent.py; python test_multi_tool.py; python test_memory.py; python test_rag.py; python test_planning.py

python index.py                                  # rebuild index (needs :8081)
python main.py                                   # one-shot, new session
python main.py --plan "question"                 # plan first, then execute
python main.py --chat                            # interactive REPL
python main.py --chat --plan                     # REPL starting in planning mode
python main.py --session demo "question"         # resume or create a session
python main.py --list-sessions
```

REPL commands: `/help`, `/history`, `/memory`, `/plan`, `/trace`, `/new`, `/exit`.

Agent limits: `max_steps=6`, `max_tool_calls=8`, `max_calls_per_step=4`,
`max_repeats=2`, `max_history_turns=6`, tool timeout 10 s, result cap 4000 chars.
Planning: `MAX_PLAN_STEPS=6`, `max_step_attempts=2`, `max_replans=1`, plan-wide
budget = `max_steps × len(steps)` LLM calls and `max_tool_calls × len(steps)` tools.

## Design decisions locked in

**Milestone 7**
- Memory = tools write + prompt injects (so a weak model recalls without calling recall).
- Windowing = last N complete turns, applied before the new user message is added.
- Persistence = one JSON file per session, atomic write.

**Milestone 8**
- Dedicated embedding model (nomic-embed-text v1.5 Q8_0) on a second server, because the
  chat model cannot serve embeddings. Prefixes `search_document:` / `search_query:` are
  applied by `EmbeddingClient`, not by the caller.
- Vector store = JSON + brute-force cosine in pure Python (no numpy, no FAISS). Fine at
  this scale and fully inspectable.
- Chunking = 800 chars, 100 overlap, prefers paragraph/sentence boundaries.
- Sources are docs-relative (`handbook.md`), and `search_docs` returns score + source +
  chunk index so answers can be traced.

**Retrieval hardening (after M8)**
- Hybrid retrieval: dense cosine **and** BM25 over the same chunks, merged with
  reciprocal rank fusion (k=60). BM25 rescues exact tokens (error codes, ticket ids)
  that embeddings blur; dense rescues paraphrases that BM25 misses. RRF merges on
  *position*, so the two incomparable score scales never need calibrating.
- Cross-encoder rerank: top 20 fused candidates go to `bge-reranker-v2-m3` (`:8082`),
  which reads query+passage jointly and reorders. Final top-k is the reranked order.
- The reranker is optional by design: any exception logs a warning and the tool returns
  the fused order, so retrieval degrades instead of failing.
- Score labels state their source: `0.912 rerank` or `0.033 rrf / 0.792 dense`.
  RRF scores are positional (~1/61 for rank 1) and are not comparable to cosine.
- The reranker server returns raw logits, so `to_probabilities()` applies a sigmoid
  (monotonic, ranking unchanged) and passes values through if a build already returns
  0..1. Raw logits looked like `4.70` vs `-11.03`; probabilities look like `0.991` vs
  `0.00002` and read far better in a prompt.
- Incremental indexing: `index/docs.json` stores a sha256 per source file. Unchanged
  files are reused, changed files re-embedded, removed files dropped. A change of
  embedding model forces a full rebuild (old vectors are invalid).
- `index.py` prints `Embedded X file(s), reused Y, removed Z.`

**Milestone 9**
- Planning is opt-in (`--plan`, `/plan`) so the normal path stays byte-for-byte
  the same and the cost is measurable.
- A plan step is a **goal**, never a tool call. The planner sees the question,
  not the tool schemas; execution always goes through the existing loop and
  `execute_tool`.
- Plans are validated data. Bad output becomes a one-step fallback equal to the
  original question (pre-M9 behaviour), never a crash.
- Guards: 6 steps max, one shared budget for the whole plan, 2 attempts per
  step, 1 replan. Retries include the failure in the prompt.
- A step whose tool calls all failed is a failed step, even if the model wrote
  a confident answer.
- After a multi-step plan succeeds, one synthesis call answers the original
  question and is told not to describe the plan.

## Known issues / gotchas

1. **Qwen3-1.7B cannot order dependent tool calls** ("read CSV, total it, write a report"
   → it invents the number). Scripted test proves orchestration is correct.
2. **Qwen3-1.7B ignores memory for vague meta-questions** ("What do you know about me?"),
   though targeted questions work. Model capability, not code.
3. `search_docs` needs the `:8081` server and a built index. Missing index → clean
   `Tool execution error` string. Missing reranker → warning in the log, fused order
   returned, agent keeps working.
4. `recall` search is keyword + 4-char prefix matching; `search_docs` is the semantic path.
5. Index JSON stores full embeddings rounded to 5 decimals: ~8 KB per chunk (was ~17 KB
   unrounded). 1000 chunks ≈ 8 MB — fine, but not a design for millions.
6. `zoneinfo` on Windows needs `tzdata` (installed in the venv).
7. Tool timeout abandons a daemon thread; it does not kill a stuck C call.
8. Validation is basic: no `minimum`, `pattern`, nested objects, `additionalProperties`.
9. Console shows `×` as `?`/`�` on the default codepage; cosmetic only.
10. Reranking costs one extra HTTP round trip per query (~50-100 ms locally). Candidate
    pool is 20; raising it improves recall but costs linearly.
11. Tests call `disable_reranker()` at import so tool tests never touch `:8082`;
    reranker behaviour is tested with `FakeReranker`.
12. **Tool selection lives in the schema description, not the system prompt.** Adding
    "policies, incident runbook, error codes E-1042/E-2077, project" to the `search_docs`
    description is what made Qwen3-1.7B call it. Before that it answered policy questions
    from its own knowledge and even said "no specific tool is available". Keep concrete
    domain keywords in every tool description.
13. The sigmoid is applied only when any score falls outside 0..1. If a server build
    changes units, ranking still holds (monotonic), but the printed value may compress
    toward 0.5.
14. **Long-running servers get reaped in this environment** (~1 hour after launch; the
    log ends mid-task, exit code 1, no crash). For real use, start the three
    llama-server instances in their own terminals. `search_docs` degrades to hybrid
    order when `:8082` dies; it times out after 10 s when `:8081` dies.
15. **Qwen3-1.7B over-plans.** One-fact questions produced 5 steps and ~8 LLM calls.
    The synthesis pass keeps the answer correct; the cost remains. This is why planning
    is opt-in.
16. **Plans can request side effects** (one run wrote a .py file for a pure question).
    The planner prompt now forbids unrequested file changes, but there is no hard guard;
    the tool layer still permits writes.
17. **Plan creation is not counted in the plan budget** (it happens before the budget
    exists). Replans are bounded by `max_replans`.

## Next: Milestone 10 — not yet chosen

Candidates discussed, no decision:
- Multi-agent / delegation (a second Agent as a tool) — reuses `execute_tool`.
- Observability & evaluation: an eval set with recall@k and task success rates, which
  would make M8/M9 quality measurable instead of anecdotal.
- Serving: wrap the agent in a small HTTP API with streaming and cancel.
- Tool-level plan steps with observation placeholders (revisit once a larger model is
  available).

## Milestone 9 (done) — reference

The planner produces validated JSON goals; the executor runs each goal through
the normal loop. Full write-up: `D:\AI\mini-agent-progress-milestone9.md`.

Design warnings that proved right:
- The planner only produces a plan. Execution still goes through `execute_tool`.
- Plans are bounded, inspectable JSON. Bad JSON becomes a one-step fallback.
- Expect weak plans; the executor's guards (retry, replan, budget, synthesis)
  are what make the feature usable.
