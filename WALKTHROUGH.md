# Code Walkthrough — Bespoke OLAP

This walkthrough traces the **actual execution path** through the codebase for the
optimization loop (Phase 3), which is the most complex and interesting phase.
Phases 1 and 2 follow the same infrastructure but with simpler conversation logic,
so understanding Phase 3 gives you everything you need.

Numbered `[WT-XX]` comments are embedded directly in the source files.
Read the files in the order listed below, following the step numbers.

---

## Reading Order

### 1. Entry Point — `run_optim_loop.py`

Start here. This is what you run from the command line.

**What to focus on:** How configuration is assembled and how the system bootstraps.

- `[WT-01]` Parse CLI args and extract query IDs from the conversation name
- `[WT-02]` Look up a prior run's git snapshot hash from Weights & Biases
- `[WT-03]` Build a config namespace and call `run_conv_wrapper()`

**What to ignore:** The `argparse` boilerplate. The `wandb_retrieve_metrics_for_run`
internals — just know it returns a commit hash from a previous run.

### 2. Orchestrator Setup — `main.py`

This is the central hub. `run_conv_wrapper()` does logging/wandb init, then calls
`main()` which sets up everything.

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

### 3. The Self-Steering Loop — `conversations/optimization_conversation.py`

This is where the optimization logic lives. `OptimizationConversation.run()` is
the main loop.

**What to focus on:** The stage definitions and the per-query optimization loop.

- `[WT-11]` `_build_stages()` — defines the 4 optimization stages with their
  prompt generators and improvement targets
- `[WT-12]` `run()` — the main loop:
  - Assemble system prompts (pretext, constraints)
  - Verify initial correctness
  - Pin CPU core
  - Add tracing instrumentation (in batches of 3 queries)
  - Create per-query conversation branches
  - For each stage × each query: run `_run_stage()`
  - Full benchmark after each stage completes
- `[WT-13]` `_run_stage()` — execute one optimization stage for one query:
  - Snapshot current state
  - Send the stage prompt to the LLM via `_exec()`
  - Measure performance after the LLM is done
  - If improved: keep. If not: revert to pre-stage snapshot.
- `[WT-14]` `_exec()` — thin wrapper around `process_prompt()` from the base class

**What to ignore:** The `check_and_feedback_correctness` retry logic (just know it
re-prompts the LLM if validation fails). The wandb logging details.

### 4. Prompt Dispatch — `conversations/conversation.py`

The abstract base class that both conversation modes inherit from.

**What to focus on:** `process_prompt()` — the bridge between conversation logic
and the LLM agent.

- `[WT-15]` `process_prompt()` — resolves the user's choice (use/replace/insert/
  compact), then calls the callback (`handle_prompt` from main.py)
- `[WT-16]` Special markers — `COMPACTION_MARKER`, `VALIDATE_ON/OFF` are not
  sent to the LLM; they're intercepted by `handle_prompt` to control behavior

**What to ignore:** The interactive UI code (`_ask_choice`, `_ask_multiline`,
notification logic). In `--auto_u` mode, all of this is bypassed.

### 5. The Run Tool — `tools/fasttest/run.py`

The most important tool. Called by the LLM agent (and by the optimization loop
directly via `external_call=True`).

**What to focus on:** `run_worker()` — the full compile→execute→validate pipeline.

- `[WT-17]` Compile with caching — sets CXX flags (`-O3`, `-DTRACE`), calls cached compiler
- `[WT-18]` Launch/reuse the C++ engine process via `FastTestPool`
- `[WT-19]` Execute queries via callback — sends args to the process, reads results
- `[WT-20]` Validate output — delegates to `QueryValidator.exec_and_validate()`

**What to ignore:** The `RunArgs`/`RunArgsTrace` pydantic models (just schema for
the LLM's function calling). The `make_run_tool` wrapper.

### 6. Validation — `tools/validate_tool/query_validator_class.py`

**What to focus on:** `exec_and_validate()` — how correctness is checked.

- `[WT-21]` Check validation cache (keyed on snapshot hash + query + scale factor)
- `[WT-22]` Generate parameterized query instantiations from `QueryCache`
- `[WT-23]` Execute via callback and validate against DuckDB reference results

**What to ignore:** Cache path computation details. The `_parse_output` function
(just parses `<RUN_NR> | Execution ms: <num>` lines from stdout).

### 7. Prompt Templates — `conversations/prompts_gen.py` and `conversations/prompts/`

**What to focus on:** How each stage's prompt is constructed.

- `[WT-24]` `prompts_gen.py` — loads `.txt` templates, fills in `$variables`
  via `string.Template`
- Read the actual template files in `conversations/prompts/` to see what the LLM
  receives at each stage:
  - `optim_constraints.txt` — the hard rules
  - `optim_with_sample_plan.txt` — Stage 1 (DuckDB plan)
  - `optim_w_trace.txt` — Stage 2 (profiling)
  - `optim_w_expert_knowledge.txt` + `expert_knowledge.txt` — Stage 3
  - `optim_w_human_reference.txt` — Stage 4

### 8. Git Snapshotter — `llm_cache/git_snapshotter.py`

**What to focus on:** `snapshot()` and `restore()` — how workspace states are saved
and rolled back.

- `[WT-25]` `snapshot()` — `git add -A && git commit`, stores ref at `refs/snapshots/*`
- `[WT-26]` `restore()` — `git switch --detach <hash> && git reset --hard <hash>`

**What to ignore:** Ref sanitization, remote push/fetch, the `_pin_repo_env` internals.

### 9. C++ Engine Template — `misc/fasttest/db.cpp`

**What to focus on:** The hot-reload pipeline architecture.

- `[WT-27]` The 3-stage pipeline: loader → builder → query, each a separate `.so`
- `[WT-28]` Communication: Python ↔ C++ via pipe file descriptors (P2C_FD, C2P_FD)

The agent generates/modifies `loader_impl.cpp`, `builder_impl.cpp`, and
`query_impl.cpp`. The host process (`db.cpp`) and the API headers are fixed.

---

## The Complete Flow (Summary)

```
You run: python run_optim_loop.py --conv runoptim1-22v1 --bespoke_storage ...

[WT-01..03] run_optim_loop.py
    │  Parse args, look up snapshot hash from wandb, build config
    ▼
[WT-04] main.py:run_conv_wrapper()
    │  Setup logging, wandb, weave
    ▼
[WT-05..08] main.py:main()
    │  Restore snapshot → create tools → create LLM model → create Agent
    │
    │  Define handle_prompt callback [WT-09]:
    │    prompt → Runner.run(agent, input=prompt, max_turns=75)
    │               → LLM calls tools in a loop until done
    │                   ├── ApplyPatch (edit C++ files)
    │                   ├── Shell (run commands)
    │                   ├── Compile (gcc -O3 -flto)
    │                   └── Run [WT-17..20]
    │                         ├── compile (cached)
    │                         ├── launch C++ engine [WT-27..28]
    │                         ├── send queries, read results
    │                         └── validate vs DuckDB [WT-21..23]
    ▼
[WT-10] Create OptimizationConversation, call conv.run()
    ▼
[WT-12] OptimizationConversation.run()
    │  1. Verify initial correctness
    │  2. Pin CPU core (prompt LLM)
    │  3. Add tracing instrumentation (prompt LLM, 3 queries at a time)
    │  4. For each stage (sample_plan → trace → expert → human_ref):
    │       For each query:
    │         ├── Switch to query's conversation branch
    │         ├── Measure baseline runtime
    │         ├── _run_stage() [WT-13]:
    │         │     ├── Record pre-stage snapshot
    │         │     ├── _exec() [WT-14] → process_prompt() [WT-15]
    │         │     │     → handle_prompt [WT-09] → Runner.run()
    │         │     │       (LLM iterates: edit code, compile, run, read traces, repeat)
    │         │     ├── Measure post-stage runtime
    │         │     └── If no improvement: restore pre-stage snapshot [WT-26]
    │         └── Compact conversation
    │       Full benchmark all queries after stage completes
    ▼
    Done. Final metrics logged to wandb.
```

---

## Phases 1 & 2 (Briefer)

Phases 1 and 2 use the same `main.py` infrastructure but with `ScriptedConversation`
instead of `OptimizationConversation`. The only difference is the conversation mode:

**Phase 1** (`run_gen_storage_plan.py`): Creates a single prompt asking the LLM to
design a storage layout. Saves `storage_plan.txt`. That's it.

**Phase 2** (`run_gen_base_impl.py`): Creates a list of ~15 prompts that walk the
LLM through building the engine from scratch:
1. Create a TODO plan
2. Implement the builder (Parquet → in-memory)
3. Compile and test
4. Add timing measurement
5. Implement each query (one at a time, with validation after each)
6. Full validation across all scale factors
7. Benchmark
8. Optimize build time

Each prompt is fed to `handle_prompt` → `Runner.run()` → the LLM iterates with
tools until it finishes that step. `ScriptedConversation.run()` just loops through
the prompt list sequentially.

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
