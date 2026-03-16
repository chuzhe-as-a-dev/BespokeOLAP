# Code Walkthrough — Bespoke OLAP

This walkthrough traces the **actual execution path** through the codebase,
following the three phases in the order they run: storage plan → base
implementation → optimization. Numbered `[WT-XX]` comments are embedded
directly in the source files so you can read the code with context.

The three phases share the same infrastructure (`main.py`, tools, caching,
snapshotter). Phases 1 and 2 are simpler (scripted prompt sequences), while
Phase 3 (optimization) adds a self-steering loop with regression detection.
We walk through shared infrastructure first, then each phase.

---

## Part A: Shared Infrastructure

Read these files first — they are used by all three phases.

### A1. Orchestrator — `main.py`

This is the central hub. Every phase script calls `run_conv_wrapper()` here.

**What to focus on:** The setup sequence and the `handle_prompt` callback.

- `[WT-04]` `run_conv_wrapper()` — logging, wandb, then `asyncio.run(main(args))`
- `[WT-05]` Workspace preparation — snapshot restore or empty init
- `[WT-06]` Tool creation — the 4 tools the LLM agent can call
- `[WT-07]` Model + caching setup — LLM client with disk-based response cache
- `[WT-08]` Agent creation — OpenAI `Agent` object with tools and instructions
- `[WT-09]` `handle_prompt()` — **the core callback**. Each prompt from the
  conversation triggers this, which calls `Runner.run()` to let the LLM agent
  iterate with tools until it's done (up to `max_turns` tool calls).
- `[WT-10]` Conversation object creation and `conv.run()` — dispatches to either
  `ScriptedConversation` or `OptimizationConversation`

**What to ignore:** The litellm vs OpenAI branching (same idea, different client).
The wandb metrics hook details. The `artifacts_in_context` assembly.

### A2. Prompt Dispatch — `conversations/conversation.py`

The abstract base class that both conversation modes inherit from.

**What to focus on:** `process_prompt()` — the bridge between conversation logic
and the LLM agent.

- `[WT-15]` `process_prompt()` — resolves the user's choice (use/replace/insert/
  compact), then calls the callback (`handle_prompt` from main.py)
- `[WT-16]` Special markers — `COMPACTION_MARKER`, `VALIDATE_ON/OFF` are not
  sent to the LLM; they're intercepted by `handle_prompt` to control behavior

**What to ignore:** The interactive UI code (`_ask_choice`, `_ask_multiline`,
notification logic). In `--auto_u` mode, all of this is bypassed.

### A3. The Run Tool — `tools/fasttest/run.py`

The most important tool. Called by the LLM agent (via function calling) and by
the optimization loop directly (via `external_call=True`).

**What to focus on:** `run_worker()` — the full compile→execute→validate pipeline.

- `[WT-17]` Compile with caching — sets CXX flags (`-O3`, `-DTRACE`), calls cached compiler
- `[WT-18]` Launch/reuse the C++ engine process via `FastTestPool`
- `[WT-19]` Execute queries via callback — sends args to the process, reads results
- `[WT-20]` Validate output — delegates to `QueryValidator.exec_and_validate()`

**What to ignore:** The `RunArgs`/`RunArgsTrace` pydantic models (just schema for
the LLM's function calling). The `make_run_tool` wrapper.

### A4. Validation — `tools/validate_tool/query_validator_class.py`

**What to focus on:** `exec_and_validate()` — how correctness is checked.

- `[WT-21]` Check validation cache (keyed on snapshot hash + query + scale factor)
- `[WT-22]` Generate parameterized query instantiations from `QueryCache`
- `[WT-23]` Execute via callback and validate against DuckDB reference results

**What to ignore:** Cache path computation details. The `_parse_output` function
(just parses `<RUN_NR> | Execution ms: <num>` lines from stdout).

### A5. Prompt Templates — `conversations/prompts_gen.py` and `conversations/prompts/`

**What to focus on:** How prompts are constructed from templates.

- `[WT-24]` `prompts_gen.py` — loads `.txt` templates, fills in `$variables`
  via `string.Template`
- Read the actual template files in `conversations/prompts/` to see what the LLM
  receives at each stage (detailed under Phase 3 below)

### A6. Git Snapshotter — `llm_cache/git_snapshotter.py`

**What to focus on:** `snapshot()` and `restore()` — how workspace states are saved
and rolled back.

- `[WT-25]` `snapshot()` — `git add -A && git commit`, stores ref at `refs/snapshots/*`
- `[WT-26]` `restore()` — `git switch --detach <hash> && git reset --hard <hash>`

**What to ignore:** Ref sanitization, remote push/fetch, the `_pin_repo_env` internals.

### A7. C++ Engine Template — `misc/fasttest/db.cpp`

**What to focus on:** The hot-reload pipeline architecture.

- `[WT-27]` The 3-stage pipeline: loader → builder → query, each a separate `.so`
- `[WT-28]` Communication: Python ↔ C++ via pipe file descriptors (P2C_FD, C2P_FD)

The agent generates/modifies `loader_impl.cpp`, `builder_impl.cpp`, and
`query_impl.cpp`. The host process (`db.cpp`) and the API headers are fixed.

---

## Part B: The Three Phases

### Phase 1: Storage Plan — `run_gen_storage_plan.py`

The simplest phase. Creates a single prompt asking the LLM to analyze the target
queries and design a custom in-memory data layout.

**Flow:**
```
run_gen_storage_plan.py
  │  Parse query IDs from conv name (e.g. "storageplan1-22v1" → queries 1..22)
  │  Build a single prompt: "analyze these queries and design a storage layout"
  │  Write prompt to conversation JSON file
  │  Call run_conv_wrapper()
  ▼
main.py [WT-04..10]
  │  Create empty snapshot, copy C++ template to ./output/
  │  Create ScriptedConversation with 1 prompt
  │  conv.run() → process_prompt() [WT-15] → handle_prompt [WT-09]
  ▼
LLM agent loop
  │  Reads queries.txt and schema
  │  Uses ShellTool + ApplyPatch to write storage_plan.txt
  ▼
Done. storage_plan.txt saved, workspace snapshotted.
```

**What to read:** `run_gen_storage_plan.py` — just 118 lines. The `create_conversation()`
function contains the single prompt that asks for a "creative in-memory storage-layout
summary." The prompt encourages "unconventional and novel storage designs."

**Conversation mode:** `ScriptedConversation` (`conversations/scripted_conversation.py`)
— loads prompts from JSON, iterates through them. For Phase 1 there's just one.

### Phase 2: Base Implementation — `run_gen_base_impl.py`

Generates a complete, working C++ engine from scratch via a sequence of ~15 scripted
prompts.

**Flow:**
```
run_gen_base_impl.py
  │  Parse query IDs, optionally load storage plan from Phase 1 snapshot
  │  Build ~15 prompts via create_conversation()
  │  Call run_conv_wrapper()
  ▼
main.py [WT-04..10]
  │  Create empty snapshot, copy C++ template to ./output/
  │  Write queries.txt with SQL and placeholder definitions
  │  Create ScriptedConversation with ~15 prompts
  │  conv.run() → iterate through prompts sequentially:
  ▼
Prompt sequence (each triggers handle_prompt [WT-09] → Runner.run()):
  │
  │  ┌─ <<VALIDATE_OFF>>                    [WT-16] intercepted, not sent to LLM
  │  ├─ "You are an expert database          System prompt + planning:
  │  │   engineer. Write a specialized        LLM creates a TODO plan, writes it to file
  │  │   high-performance database engine..."
  │  ├─ "Finish all TODOs. Focus on the      LLM implements builder_impl.cpp
  │  │   build logic..."                      (Parquet → in-memory data structure)
  │  ├─ "Execute and check termination..."   LLM compiles and runs, fixes errors
  │  ├─ "Add time measurement..."            LLM adds execution timing
  │  ├─ <<VALIDATE_ON>>                      [WT-16] enables correctness checking
  │  ├─ <<VALIDATE_OUTPUT_STDOUT_OFF>>       [WT-16] quiets successful output
  │  │
  │  │  For each query (one at a time):
  │  ├─ "Implement query {id}..."            LLM writes query execution code
  │  ├─ "Check correctness via run tool..."  LLM runs, validates vs DuckDB [WT-17..23]
  │  ├─ <<COMPACTION>>                       [WT-16] compress conversation history
  │  │  (repeat for next query)
  │  │
  │  ├─ "Check all queries together..."      Full validation at multiple scale factors
  │  ├─ "Benchmark at scale factor 20..."    Performance measurement
  │  └─ "Optimize the build..."              LLM adds multithreading to data ingestion
  ▼
Done. Working C++ engine snapshotted. Snapshot hash logged to wandb.
```

**What to read:** `run_gen_base_impl.py` — the `create_conversation()` function
(line ~114) assembles the prompt list. Read it to see exactly how each prompt is
worded and how queries are fed to the LLM one at a time with validation after each.

**Key detail:** The `<<VALIDATE_ON>>`, `<<VALIDATE_OFF>>`, and `<<COMPACTION>>`
markers are mixed into the prompt list but never reach the LLM — they're intercepted
by `handle_prompt` [WT-16] to toggle validation and trigger context compression.

### Phase 3: Optimization Loop — `run_optim_loop.py` + `conversations/optimization_conversation.py`

The most complex phase. Loads the Phase 2 snapshot and iteratively optimizes each
query through 4 stages.

**Entry point flow:**
- `[WT-01]` Parse CLI args and extract query IDs from the conversation name
- `[WT-02]` Look up Phase 2's git snapshot hash from Weights & Biases
- `[WT-03]` Build config with `conv_mode="optimization"` and call `run_conv_wrapper()`

This enters `main.py` as usual [WT-04..10], but this time:
- `[WT-05]` restores the Phase 2 snapshot (instead of creating an empty one)
- `[WT-10]` creates an `OptimizationConversation` (instead of `ScriptedConversation`)

**The optimization loop** (`OptimizationConversation.run()` [WT-12]):

```
OptimizationConversation.run() [WT-12]
  │
  │  1. Verify Phase 2 code is correct
  │  2. Prompt LLM to pin execution to CPU core 3
  │  3. Prompt LLM to add profiling instrumentation (#ifdef TRACE)
  │     (in batches of 3 queries, with compaction between batches)
  │  4. Create per-query conversation branches
  │
  │  For each stage [WT-11]:
  │    ┌──────────────────────────────────────────────────────────────────┐
  │    │ Stage 1: "Sample Plan"  — DuckDB execution plan as hint        │
  │    │ Stage 2: "Trace"        — profiling data, target 10x speedup   │
  │    │ Stage 3: "Expert Know." — 19 optimization principles, target 2x│
  │    │ Stage 4: "Human Ref."   — "optimize as Neumann would", tgt 2x  │
  │    └──────────────────────────────────────────────────────────────────┘
  │    For each query:
  │      ├─ Switch to query's conversation branch
  │      ├─ Measure baseline runtime (run_tool with external_call=True)
  │      ├─ _run_stage() [WT-13]:
  │      │    ├─ Record pre-stage git snapshot
  │      │    ├─ Build prompt from stage template [WT-24]
  │      │    │   (fills in: query_id, current runtime, target runtime, constraints)
  │      │    ├─ _exec() [WT-14] → process_prompt() [WT-15]
  │      │    │     → handle_prompt [WT-09] → Runner.run()
  │      │    │       LLM iterates (up to 125-150 turns):
  │      │    │         read tracing_output.log → edit code → compile → run → repeat
  │      │    ├─ Measure post-stage runtime
  │      │    └─ Decision:
  │      │         improved?  → keep changes
  │      │         regressed? → git restore to pre-stage snapshot [WT-26]
  │      └─ Compact conversation (<<COMPACTION>>)
  │    Full benchmark all queries after stage completes
  ▼
Done. Final metrics logged to wandb.
```

**What to read in `conversations/optimization_conversation.py`:**

- `[WT-11]` `_build_stages()` — the 4 stage definitions with their prompt generators
- `[WT-12]` `run()` — the main loop (setup → instrumentation → stage×query loop)
- `[WT-13]` `_run_stage()` — one stage for one query (prompt → measure → keep/revert)
- `[WT-14]` `_exec()` — calls `process_prompt()` → `handle_prompt` → `Runner.run()`

**What to ignore:** The `check_and_feedback_correctness` retry logic (just know it
re-prompts the LLM if validation fails). The wandb logging details.

**Prompt templates** (read these in `conversations/prompts/` to understand what the
LLM actually sees at each stage):
- `optim_constraints.txt` — hard rules (single-threaded, no cheating, etc.)
- `optim_with_sample_plan.txt` — Stage 1 (DuckDB plan as structural hint)
- `optim_w_trace.txt` — Stage 2 (bottleneck identification from profiling data)
- `optim_w_expert_knowledge.txt` + `expert_knowledge.txt` — Stage 3 (19 tips)
- `optim_w_human_reference.txt` — Stage 4 (expert-style final polish)

---

## Full Pipeline Summary

```
Phase 1: python run_gen_storage_plan.py --conv storageplan1-22v1 ...
    │  LLM designs custom in-memory data layout → storage_plan.txt
    │  Snapshot saved, hash logged to wandb
    ▼
Phase 2: python run_gen_base_impl.py --conv basef1-22v1 --with_storage_plan ...
    │  LLM generates complete C++ engine via ~15 scripted prompts
    │  Each query implemented and validated one at a time
    │  Snapshot saved, hash logged to wandb
    ▼
Phase 3: python run_optim_loop.py --conv runoptim1-22v1 --bespoke_storage ...
    │  Loads Phase 2 snapshot [WT-01..03]
    │  Adds profiling instrumentation
    │  For each stage × each query:
    │    LLM optimizes code (up to 150 tool-call turns per stage)
    │    Keep if faster, revert if not [WT-13]
    ▼
Result: Optimized C++ OLAP engine, benchmarked against DuckDB
```

All three phases share the same core loop:

```
Phase script → run_conv_wrapper() [WT-04] → main() [WT-05..08]
  → Conversation.run()
    → process_prompt() [WT-15] → handle_prompt [WT-09]
      → Runner.run(agent, input=prompt, max_turns=N)
        → LLM generates tool calls in a loop:
            ├── ApplyPatch (edit C++ files)
            ├── Shell (run commands)
            ├── Compile (gcc -O3 -flto)
            └── Run [WT-17..20]
                  ├── compile (cached)
                  ├── launch C++ engine [WT-27..28]
                  ├── send queries, read results
                  └── validate vs DuckDB [WT-21..23]
```

---

## Recommended Reading Order

If you want to understand the full pipeline end-to-end:

1. **`run_gen_storage_plan.py`** — simplest entry point, see how a phase script works
2. **`main.py`** [WT-04..10] — the shared orchestrator, especially `handle_prompt` [WT-09]
3. **`conversations/conversation.py`** [WT-15..16] — how prompts reach the LLM
4. **`conversations/scripted_conversation.py`** — trivial loop (just `while idx < len(prompts)`)
5. **`run_gen_base_impl.py`** — the ~15-prompt sequence for building the engine
6. **`tools/fasttest/run.py`** [WT-17..20] — how compile/run/validate works
7. **`tools/validate_tool/query_validator_class.py`** [WT-21..23] — correctness checking
8. **`misc/fasttest/db.cpp`** [WT-27..28] — the C++ hot-reload host process
9. **`run_optim_loop.py`** [WT-01..03] — the optimization entry point
10. **`conversations/optimization_conversation.py`** [WT-11..14] — the self-steering loop
11. **`conversations/prompts/`** — read the template files to see what the LLM receives
12. **`llm_cache/git_snapshotter.py`** [WT-25..26] — snapshot and rollback

If you only care about the optimization loop (Phase 3), start at step 9.

---

## Files You Can Safely Ignore

- `benchmark/` — Standalone benchmarking, separate from the agent loop
- `plots/` — Paper figure generation
- `tests/` — Test suite
- `utils/cli_config.py` — Argparse boilerplate
- `utils/wandb_stats_logging.py` — Metrics logging details
- `utils/weave_cache.py` — Weave cache directory setup
- `tools/litellm_apply_patch.py`, `tools/litellm_shell.py` — LiteLLM variants of
  the standard tools (same idea, different API)
- `llm_cache/cached_openai_responses_model.py` — LLM caching internals (just know
  it caches API calls to disk, keyed on prompt + snapshot hash)
- `misc/fasttest/utils/` — C++ plugin loading / hot-reload infrastructure details
