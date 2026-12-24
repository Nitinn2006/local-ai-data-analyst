# Local Data Pipeline

A local-first CSV profiling, cleaning, and analytics pipeline built for consumer hardware (4 GB VRAM). It pairs deterministic Python data-quality checks and safe execution with local Ollama models (`qwen3:4b` and `qwen2.5-coder:3b`) and a locked-down DuckDB 2.0.1 SQL sandbox, wrapped in a thin Streamlit UI.

## Architecture

```mermaid
flowchart LR
    CSV["Raw CSV"] --> P["profiler.py\nDeterministic Profile"]
    P --> PL["planner.py\nqwen3:4b + Pydantic Plan"]
    PL --> E["executor.py\nSafe Cleaning + Diff"]
    CSV --> E
    E --> C["Cleaned CSV +\nAudit Report JSON"]
    C --> A["analyst.py\nqwen2.5-coder:3b -> SQL + ChartSpec"]
    A --> S["sandbox.py\nSubprocess DuckDB 2.0.1"]
    S --> UI["app.py\nStreamlit UI + Plotly"]
    C --> UI
```

## Key Features

- **Deterministic-first profiling (`profiler.py`)** — Reads CSVs as raw strings with encoding fallback (`utf-8-sig` → `cp1252` → `latin-1`) without pandas NA coercion so placeholders (`"N/A"`, `"-"`) stay distinct from truly empty cells. Scans full columns for blank rows, duplicates, whitespace, mixed case, currency/numeric text, mixed date formats, negative values, and IQR-3× outliers.
- **Constrained local planning (`planner.py`)** — Uses Ollama structured outputs with dynamic column-name `enum` constraints, compact profile serialization, and coarse dynamic `num_ctx` buckets (`4096`, `8192`, `16384`) to avoid unnecessary KV-cache reloads.
- **Guarded deterministic execution (`executor.py`)** — Never executes LLM prose. Dispatches strictly on `CleaningStep.action` in a safe fixed order, rolls back steps on failure or `>10%` coercion loss, refuses to overwrite inputs, writes atomically, drops completely blank rows, and optionally fills missed safe profiler steps (`auto_augment`). Emits a before/after `profiler_csv()` diff, `verification_checks`, and `unaddressed_issues`.
- **Sandboxed analytics (`sandbox.py` + `analyst.py`)** — Runs read-only DuckDB `SELECT`/`WITH` queries in a separate subprocess with a timeout, row cap, comment/quote-aware keyword guard (rejects DDL/DML/`CONNECT`/`SET`/`RESET`/`$$`), and engine lock-down (`enable_external_access=false`, `lock_configuration=true`, `autoinstall_known_extensions=false`, `autoload_known_extensions=false`, `memory_limit='1GB'`). Charts use a declarative Pydantic `ChartSpec` rendered by `plotly.express` with a self-healing SQL retry loop.
- **Thin Streamlit UI (`app.py`)** — Three tabs (**Profile**, **Plan & Clean**, **Ask & Chart**) with human-in-the-loop plan checkboxes, a **Quick Clean (no AI)** option, automatic `ollama.ps()` VRAM unloading when switching models, clear Ollama error hints, and download buttons for the cleaned CSV and audit report.

## Default Model Routing

Evaluated on an ASUS VivoBook 16X (i5-12500H, RTX 2050 4 GB VRAM, 16 GB RAM). See [docs/model_benchmark_report.md](docs/model_benchmark_report.md) for the full comparison.

| Stage | Default Model | `think` | Why |
| :--- | :--- | :---: | :--- |
| Cleaning planner (`planner.py`) | `qwen3:4b` | `False` | `5.5 / 6` bug score, `0` false positives, most complete executable `steps` (`51.67 s`, `2.5 GB`) |
| SQL analyst (`analyst.py`) | `qwen2.5-coder:3b` | `None` | Fast single-table DuckDB SQL on 4 GB VRAM (`40.7 tok/s`, `1.9 GB`) |

## Quick Start

Requires Python 3.12+, [`uv`](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com/).

```bash
# 1. Install dependencies
uv sync

# 2. Pull local models (make sure Ollama is running)
ollama pull qwen3:4b
ollama pull qwen2.5-coder:3b

# 3. Launch the Streamlit app
uv run streamlit run app.py
```

Inside the app, upload any CSV or click **Load demo (messy_data.csv)** in the sidebar.

## CLI Usage

```bash
# Profile a CSV (<1s, no Ollama required)
uv run data-pipeline data/messy_data.csv

# Plan + clean using qwen3:4b + deterministic gap-fill (auto_augment on by default)
uv run python -m data_pipeline.executor data/messy_data.csv --output data/cleaned_messy_data.csv --report data/cleaning_report.json

# Clean with a saved plan JSON (no Ollama required)
uv run python -m data_pipeline.executor data/messy_data.csv --plan docs/benchmark_outputs/qwen3_4b.json --output data/cleaned_messy_data.csv --report data/cleaning_report.json

# Useful executor flags: --monthfirst | --missing-text unknown | --missing-numeric median | --no-augment

# Ask a natural-language question and export an interactive Plotly HTML chart
uv run python -m data_pipeline.analyst data/cleaned_messy_data.csv "total revenue by city excluding flagged rows" --html data/chart.html

# Run the standalone planner or multi-model benchmark
uv run python -m data_pipeline.planner
uv run python scripts/benchmark.py
```

## Verification

All smoke checks use plain Python `assert`s and temporary directories (no Ollama or test framework required):

```bash
uv run python -m py_compile app.py
uv run python scripts/check_pipeline.py
uv run python scripts/check_executor.py
uv run python scripts/check_analyst.py
```

## Project Structure

| Path | Purpose |
| :--- | :--- |
| `app.py` | Streamlit UI wiring together all pipeline stages |
| `src/data_pipeline/profiler.py` | Raw CSV loader, full-column deterministic profiler, shared `iqr_bounds()` & `compute_token_budget()` helpers |
| `src/data_pipeline/planner.py` | Ollama + Pydantic cleaning planner, column-enum schema guard, `build_deterministic_gap_steps()` |
| `src/data_pipeline/executor.py` | Deterministic cleaning executor with fixed priority order, rollbacks, blank-row removal, atomic writes, and before/after diff |
| `src/data_pipeline/sandbox.py` | Subprocess DuckDB 2.0.1 read-only SQL runner with keyword guard, timeout, row cap, and strict JSON normalization |
| `src/data_pipeline/analyst.py` | NL → DuckDB SQL → retry loop → declarative Plotly `ChartSpec` renderer |
| `scripts/benchmark.py` | Multi-model planner benchmark runner on `data/messy_data.csv` |
| `scripts/check_*.py` | Standalone verification suites for profiler/planner, executor, and sandbox/analyst |
| `docs/model_benchmark_report.md` | Hardware benchmark report and saved raw outputs under `docs/benchmark_outputs/` |

## Known Limitations & Security Boundary

- **Sandbox scope:** `sandbox.py` defends against bad SQL, runaway queries, and DuckDB file/network escapes inside the engine. It is **not** a kernel container; use Docker/gVisor for hostile multi-tenant workloads.
- **Scale ceilings:** `executor.py` runs in-memory with pandas (suited up to ~hundreds of MB); `sandbox.py` reloads the CSV per subprocess call (cache to Parquet/DuckDB for large files); `compute_token_budget()` caps single-call prompts at `max_ctx=16384`.
- **Locale & semantics:** Numeric parsing targets single-locale decimals (e.g., `1,500.00`; European `1.500,00` rolls back safely). Ambiguous numeric dates default to `DD/MM/YYYY` unless inferred or overridden via `--monthfirst`, and output dates are always ISO `YYYY-MM-DD`. Domain-specific rules (e.g., `Credit_Score > 900`), double internal spaces, and spelling synonyms (`"Bangalore"` vs. `"Bengaluru"`) are outside generic rules.
- **SQL benchmark:** `qwen2.5-coder:3b` was selected for `analyst.py` based on inference speed (`40.7 tok/s`) on 4 GB VRAM; a scored SQL accuracy benchmark against `qwen3:4b` has not yet been recorded.
