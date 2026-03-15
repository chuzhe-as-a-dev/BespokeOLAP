# Bespoke OLAP — Codebase Guide

> A guide for readers of the paper *"Bespoke OLAP: Synthesizing Workload-Specific One-size-fits-one Database Engines"* ([arXiv](https://arxiv.org/html/2603.02001v1)) who want to understand the repository structure, the agent-driven synthesis pipeline, and the design patterns that make it work. Written for anyone interested in using LLM agents for systems-level code generation and optimization — not just database components.

---

## High-Level Architecture

The system uses an LLM agent in a tight compile–run–validate loop to synthesize and iteratively optimize a C++ OLAP query engine for a fixed set of SQL queries. The pipeline has three phases:

1. **Storage Plan Generation** — the agent designs a custom in-memory data layout for the target workload.
2. **Base Implementation** — the agent generates a complete C++ engine (data loader, builder, query executors) from scratch via a scripted prompt sequence.
3. **Optimization Loop** — the agent iteratively improves performance through four progressive stages, guided by measured speedup metrics and automatic correctness validation against DuckDB.

Each phase is a separate entry-point script that drives the same core agent loop (`main.py`).

```
┌──────────────────────────────────────────────────────────────────────┐
│                        Entry Points                                  │
│  run_gen_storage_plan.py  run_gen_base_impl.py  run_optim_loop.py   │
└─────────────┬───────────────────┬───────────────────┬────────────────┘
              │                   │                   │
              └───────────┬───────┘                   │
                          ▼                           ▼
                ┌─────────────────┐         ┌─────────────────────┐
                │ScriptedConv.    │         │OptimizationConv.    │
                │(prompt sequence)│         │(self-steering loop) │
                └────────┬────────┘         └──────────┬──────────┘
                         │                             │
                         └──────────┬──────────────────┘
                                    ▼
                          ┌──────────────────┐
                          │   main.py        │
                          │  Agent + Runner  │
                          └──────┬───────────┘
                                 │
             ┌───────────┬───────┴────────┬──────────────┐
             ▼           ▼                ▼              ▼
       ApplyPatch    ShellTool      CompileTool      RunTool
      (edit C++)   (shell cmds)   (gcc -O3 -flto)  (exec + validate)
             │           │                │              │
             └───────────┴────────┬───────┴──────────────┘
                                  ▼
                        ┌──────────────────┐
                        │   ./output/      │
                        │  C++ workspace   │
                        │  (git-versioned) │
                        └──────────────────┘
```

---

## Directory Structure

```
BespokeOLAP/
├── main.py                         # Core agent orchestrator
├── run_gen_storage_plan.py         # Phase 1: Storage plan generation
├── run_gen_base_impl.py            # Phase 2: Base implementation generation
├── run_optim_loop.py               # Phase 3: Optimization loop
│
├── conversations/                   # Conversation management
│   ├── conversation.py             # Abstract base class with interactive control
│   ├── scripted_conversation.py    # Pre-defined prompt sequence iterator
│   ├── optimization_conversation.py # Self-steering multi-stage optimization loop
│   ├── prompts_gen.py              # Prompt template engine (string.Template-based)
│   └── prompts/                    # Prompt template files (plain text)
│       ├── expert_knowledge.txt    # 19 performance optimization principles
│       ├── optim_constraints.txt   # Hard constraints the agent must obey
│       ├── optim_pretext_general.txt
│       ├── optim_pretext_optim.txt
│       ├── optim_pinning.txt       # CPU core pinning instructions
│       ├── optim_add_timings_collect_stats.txt  # Tracing instrumentation spec
│       ├── optim_with_sample_plan.txt           # DuckDB plan-guided optimization
│       ├── optim_w_trace.txt                    # Trace-statistics-guided optimization
│       ├── optim_w_expert_knowledge.txt         # Domain expert tips
│       └── optim_w_human_reference.txt          # Expert-style polishing
│
├── tools/                           # Agent tool implementations
│   ├── workspace_editor.py         # File editing via unified diffs
│   ├── shell_executor.py           # Sandboxed shell execution
│   ├── sandbox.py                  # Landlock-based sandboxing
│   ├── fasttest/                   # Compile & run tools
│   │   ├── compile.py              # C++ compilation with caching
│   │   ├── run.py                  # Query execution + validation orchestration
│   │   ├── pool.py                 # Process pool for the C++ engine
│   │   └── utils.py
│   └── validate_tool/              # Correctness validation against DuckDB
│       ├── query_validator_class.py # Validates outputs at multiple scale factors
│       ├── query_cache.py          # Caches DuckDB reference results
│       ├── run_and_check_queries.py # Execution and comparison logic
│       └── duckdb_connection_manager.py
│
├── llm_cache/                       # Caching and versioning infrastructure
│   ├── cached_openai_responses_model.py  # OpenAI API response caching
│   ├── cached_litellm_model.py           # LiteLLM alternative caching
│   ├── cached_compaction_session.py      # Context compaction caching
│   ├── git_snapshotter.py                # Git-based workspace versioning
│   └── utils.py
│
├── misc/fasttest/                   # C++ engine template (copied to ./output/)
│   ├── db.cpp                      # Host process with hot-reload pipeline
│   ├── loader_api.hpp / .cpp       # Data loading API (from Parquet)
│   ├── loader_impl.cpp / .hpp      # Loader implementation (agent-generated)
│   ├── builder_api.hpp / .cpp      # Builder API (ParquetTables → Database)
│   ├── builder_impl.cpp / .hpp     # Builder implementation (agent-generated)
│   ├── query_api.hpp / .cpp        # Query execution API
│   ├── query_impl.cpp / .hpp       # Query implementations (agent-generated)
│   └── utils/                      # Hot-reload pipeline, plugin system
│
├── dataset/                         # Benchmark workload definitions
│   ├── dataset_tables_dict.py      # Table schemas for TPC-H (8 tables) and CEB (21 tables)
│   ├── query_gen_factory.py        # Parameterized query generation
│   ├── gen_tpch/                   # TPC-H query templates
│   └── gen_ceb/                    # CEB query templates
│
├── benchmark/                       # Standalone benchmarking system
├── utils/                           # CLI config, WandB logging, helpers
├── plots/                           # Visualization scripts for paper figures
└── tests/                           # Test suite
```

---

## The Three Phases in Detail

### Phase 1: Storage Plan Generation (`run_gen_storage_plan.py`)

The simplest phase. A single prompt asks the LLM to analyze the target queries and design a custom in-memory data layout (column ordering, encoding, struct-of-arrays vs. array-of-structs, etc.). The output is saved as `storage_plan.txt` and snapshotted for later use.

**Conversation mode:** `ScriptedConversation` with 1 prompt.

### Phase 2: Base Implementation (`run_gen_base_impl.py`)

Generates a complete, working C++ engine from scratch. The script assembles a scripted conversation of ~15 prompts that walk the agent through:

1. **Planning** — create a TODO list of implementation steps
2. **Builder** — implement the data ingestion logic (Parquet → custom `Database` struct)
3. **Compile & test** — ensure the code compiles and runs without crashes
4. **Timing** — add execution time measurement
5. **Query execution** — implement each query one at a time, validating correctness after each
6. **Full validation** — run all queries together at multiple scale factors
7. **Benchmarking** — measure performance at scale factor 20
8. **Build optimization** — speed up data ingestion (e.g., multithreading)

Each query implementation is followed by a **compaction marker** that triggers conversation history compression to manage context length.

**Conversation mode:** `ScriptedConversation` with ~15 pre-written prompts.

### Phase 3: Optimization Loop (`run_optim_loop.py`)

The most sophisticated phase. It loads a snapshot from Phase 2 and runs a self-steering optimization loop with four stages per query, ordered by the nature of guidance provided:

| Stage | Name | Guidance Source | Target |
|-------|------|----------------|--------|
| 1 | **Sample Plan** | DuckDB's query execution plan (join order, cardinalities) | Structural alignment |
| 2 | **Trace** | Runtime profiling statistics (per-operator nanosecond timings) | 10x improvement |
| 3 | **Expert Knowledge** | 19 hand-written performance optimization principles | 2x improvement |
| 4 | **Human Reference** | "Optimize as Prof. Thomas Neumann would" | 2x improvement |

The loop processes queries one at a time across all stages (outer loop = stages, inner loop = queries). For each query-stage pair:

1. **Branch** the conversation (per-query conversation branches, so optimization context for one query doesn't pollute another).
2. **Measure** the baseline runtime.
3. **Prompt** the agent with stage-specific guidance and a concrete performance target.
4. **Let the agent iterate** — it edits code, compiles, runs, reads trace output, and iterates (up to 125–150 tool-call turns per stage).
5. **Measure** the post-stage runtime.
6. **Decide**: if improved, keep; if regressed, **automatically revert** to the pre-stage snapshot.
7. **Compact** the conversation to reclaim context budget.

After all queries complete a stage, a full benchmark is run across all queries to detect cross-query regressions.

**Conversation mode:** `OptimizationConversation` (self-steering).

---

## Key Design Patterns

These patterns are general enough to apply to any LLM-driven code generation/optimization system, not just database engines.

### 1. Tight Compile–Run–Validate Loop

The agent has four tools: **edit code**, **run shell commands**, **compile**, and **run + validate**. The RunTool is the most important — it compiles the code, executes the engine, and automatically validates outputs against a reference (DuckDB). This means every code change is immediately tested for correctness. The agent sees compilation errors, runtime errors, and correctness failures as tool output, which it uses to self-correct.

**Key insight:** The validation oracle is what makes unsupervised optimization possible. Without automatic correctness checking, the agent could silently break queries while "optimizing" them.

### 2. Hot-Reload Architecture

The generated C++ engine is split into three shared libraries (`libloader.so`, `libbuilder.so`, `libquery.so`) loaded by a host process (`db.cpp`). When the agent modifies and recompiles a library, the host process detects the change and reloads it — no need to restart, re-parse data, or rebuild indexes. This makes the edit–compile–test cycle fast (seconds, not minutes), which is critical because the optimization loop performs hundreds of iterations.

```
db.cpp (host process, always running)
  ├── libloader.so   ← reload on change
  ├── libbuilder.so  ← reload on change
  └── libquery.so    ← reload on change (most frequent)
```

### 3. Git-Based Workspace Versioning and Rollback

The `./output/` workspace is a git repository managed by `GitSnapshotter`. Every meaningful state (before/after each optimization stage) is captured as a named snapshot (`refs/snapshots/*`). This enables:

- **Automatic rollback**: If an optimization stage doesn't improve performance, the system restores the pre-stage snapshot and moves on to the next stage.
- **Reproducibility**: Any past state can be restored from its commit hash.
- **Cache keying**: LLM response caches and compilation caches are keyed to snapshot hashes.
- **Cross-machine sharing**: Snapshots can be pushed to a remote bare git repo and fetched elsewhere.

### 4. Multi-Layer Caching

The system caches aggressively at every level to support reruns, debugging, and cost control:

| Layer | What's Cached | Key |
|-------|--------------|-----|
| **LLM responses** | Full API responses | Hash of (prompt, tools, model config, workspace snapshot) |
| **Compilation** | Object files, shared libraries | Hash of (source content, compiler flags) |
| **Shell commands** | stdout/stderr | Hash of (command, workspace snapshot) |
| **Query validation** | DuckDB reference results | (query SQL, scale factor) |
| **Context compaction** | Compacted conversation summaries | Hash of (conversation history) |

Two replay modes leverage the cache: `--replay` (strict, fails on cache miss) and `--replay_cache` (auto-advances through cached responses, stops at first uncached call).

### 5. Progressive Prompt Escalation

Rather than giving the agent all information at once, the optimization loop feeds progressively more detailed and specialized guidance across four stages. Each stage builds on the previous one's improvements:

1. **Structural hints** (DuckDB plan) → get the algorithm right
2. **Empirical bottlenecks** (profiling traces) → fix the hot spots
3. **Domain knowledge** (expert tips) → apply low-level optimizations
4. **Expert imitation** (famous DB researcher style) → squeeze out final gains

This mirrors how a human expert would approach optimization: first get the algorithm right, then profile, then apply known tricks, then sweat the details.

### 6. Conversation Branching and Compaction

Context window management is a first-class concern:

- **Per-query conversation branches**: Each query gets its own conversation branch (via `AdvancedSQLiteSession`), preventing cross-query context pollution.
- **Compaction markers**: Special tokens (`COMPACTION_MARKER`) in the prompt sequence trigger conversation history summarization, reclaiming context budget.
- **Stage isolation**: After each optimization stage, the conversation is compacted so the next stage starts with a fresh context that includes only the essential state.

### 7. Sandboxed Execution

Shell commands run inside a **Landlock**-based sandbox (`tools/sandbox.py`) that restricts file system writes to only `./output/` and `/tmp/`. This prevents the agent from accidentally modifying the host system during its hundreds of autonomous tool calls.

### 8. Deterministic Performance Measurement

The system goes to significant lengths to ensure performance measurements are stable and reproducible:

- **CPU core pinning**: The agent is prompted to pin query execution to a single core.
- **Single-threaded execution**: Query execution is constrained to one thread.
- **Trace mode separation**: Profiling instrumentation is behind `#ifdef TRACE` with zero overhead when disabled. The agent runs with trace on for bottleneck identification and trace off for reliable benchmarking.
- **Multiple scale factors**: Validation runs at scale factors 1, 5, 10, 20 to catch correctness issues that only appear at scale.

---

## The Agent's Four Tools

| Tool | Description | Implementation |
|------|-------------|---------------|
| **ApplyPatch** | Edits files in `./output/` via unified diffs | `tools/workspace_editor.py` wrapping OpenAI's `ApplyPatchTool` |
| **ShellTool** | Runs sandboxed shell commands | `tools/shell_executor.py` with Landlock sandboxing |
| **CompileTool** | Compiles C++ code with `-O3 -flto` | `tools/fasttest/compile.py` with compilation caching |
| **RunTool** | Compiles, runs the engine, validates output against DuckDB | `tools/fasttest/run.py` → `tools/validate_tool/` |

The RunTool is the most complex — it orchestrates compilation, process management (via `FastTestPool`), query execution, result collection, and validation in a single tool call. It returns structured metrics (per-query runtimes, DuckDB comparison, correctness status) that the agent uses to guide its next action.

---

## Prompt Engineering

Prompts live in `conversations/prompts/` as plain text files with `$variable` placeholders, filled in by `conversations/prompts_gen.py` using Python's `string.Template`. This separation makes it easy to iterate on prompts without changing code.

Notable prompt design choices:

- **Hard constraints** (`optim_constraints.txt`): Explicitly tells the agent what it *cannot* do (no indexes, no precomputation, no multi-threading in queries, one storage layout for all queries). This prevents the agent from "cheating" its way to faster benchmarks.
- **Concrete targets**: Each optimization prompt includes a specific numeric target (e.g., "reduce runtime to less than 42ms"). This gives the agent a clear goal to work toward.
- **Expert knowledge injection** (`expert_knowledge.txt`): 19 numbered principles covering memory access patterns, loop optimization, branchless computation, SIMD, compiler hints, etc. These are fed to the agent as domain expertise it should apply.
- **Tracing instrumentation spec** (`optim_add_timings_collect_stats.txt`): A detailed specification for how to add profiling — RAII timers, `#ifdef TRACE` guards, machine-parsable output format (`PROFILE <name> <ns>`), and per-operator row counters. The agent instruments the code following this spec, then uses the output to identify bottlenecks.

---

## The C++ Engine Template

The agent generates code *within* a provided template (`misc/fasttest/`). The template defines:

- **`db.cpp`**: Host process that builds a hot-reload pipeline of three stages (load → build → query). It communicates with the Python orchestrator via pipe file descriptors and supports commands like `load <path>`, `build`, `query <args>`, and `reload`.
- **API headers** (`loader_api.hpp`, `builder_api.hpp`, `query_api.hpp`): Define the interfaces the agent must implement. These are fixed contracts — the agent fills in the `_impl` files.
- **Implementation stubs** (`loader_impl.cpp`, `builder_impl.cpp`, `query_impl.cpp`): Starting points the agent replaces with working implementations.

The three-library split (loader, builder, query) is the key to fast iteration: during optimization, only `libquery.so` changes, so the data doesn't need to be reloaded.

---

## Experiment Tracking

All metrics are logged to **Weights & Biases** (`wandb`) via `utils/wandb_stats_logging.py`:

- Per-query runtimes (implementation and DuckDB reference)
- Speedup ratios
- Compilation time
- Token usage and LLM cost
- Stage transitions and regression events
- Git snapshot hashes

Conversation names encode the workload and version (e.g., `tpch_basef1-22v1` = TPC-H queries 1–22, version 1) and serve as WandB run identifiers.

---

## For Researchers Wanting to Adapt This Approach

If you're interested in using LLM agents for synthesizing or optimizing systems code (not necessarily database components), the transferable ideas from this codebase are:

1. **The validation oracle pattern**: Give the agent an automatic way to verify correctness after every change. Without this, autonomous optimization is unsafe.

2. **The hot-reload pattern**: Minimize the time between code edit and result observation. The faster the feedback loop, the more iterations the agent can explore.

3. **Git-based rollback**: Treat every agent interaction as a transaction. Snapshot before, measure after, revert if worse. This makes exploration safe.

4. **Progressive prompting**: Don't dump all information at once. Feed the agent increasingly detailed guidance across multiple stages.

5. **Conversation branching**: When optimizing multiple independent components, give each its own conversation branch to avoid cross-contamination.

6. **Prompt/code separation**: Keep prompt templates as external text files with simple variable substitution. This makes prompt engineering an independent activity from code development.

7. **Multi-layer caching**: Cache everything (LLM calls, compilations, reference results). This makes the system economically viable for long optimization runs and enables exact replay for debugging.

8. **Sandboxing**: When the agent makes hundreds of autonomous tool calls, restrict its file system access to prevent accidents.
