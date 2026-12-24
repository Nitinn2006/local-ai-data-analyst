# Data Pipeline

Local CSV profiler and Ollama-backed data-cleaning planner using Pydantic structured outputs.

## Structure

- `src/data_pipeline/profiler.py` — Deterministic CSV profiler (`profiler_csv`) that detects nulls, fake nulls (without pandas NA coercion), duplicates, whitespace, mixed case, currency/numeric-text columns, mixed date formats, negative values, and IQR outliers across the full column.
- `src/data_pipeline/planner.py` — Structured cleaning planner (`create_cleaning_plan`) using Ollama + Pydantic (`CleaningPlan`) with column-name enum constraints and post-parse validation.
- `src/data_pipeline/executor.py` — Deterministic `CleaningPlan` executor (`execute_cleaning_plan`) with safe action ordering, per-step rollback, coercion-loss guards, atomic CSV writes, and before/after profiling diff.
- `src/data_pipeline/sandbox.py` — Isolated DuckDB read-only SQL runner (`run_sql`) using a subprocess, timeout, SQL keyword/comment guard, and DuckDB engine lock-down (`enable_external_access = false`, `lock_configuration = true`, `memory_limit = '1GB'`).
- `src/data_pipeline/analyst.py` — Natural-language analytics engine (`ask_dataset`) generating DuckDB SQL + declarative Plotly `ChartSpec` with a self-healing retry loop.
- `scripts/benchmark.py` — Benchmarks local Ollama models against `data/messy_data.csv` and saves JSON outputs under `docs/benchmark_outputs/`.
- `scripts/check_pipeline.py` — Assert-based smoke check for the profiler and planner validation logic (no Ollama required).
- `scripts/check_executor.py` — Assert-based smoke checks for the executor across `messy_data.csv` and synthetic edge-case CSVs.
- `scripts/check_analyst.py` — Assert-based smoke checks for the DuckDB sandbox, SQL guards, timeout/truncation, retry loop, Plotly charts, and Kaggle-style CSV edge cases.
- `docs/model_benchmark_report.md` — Model comparison report on 4 GB VRAM hardware.

## Default Model Routing

- **Cleaning planner (`planner.py`):** `qwen3:4b` with `think=False` — stronger multi-step audit completeness and zero false positives.
- **SQL analyst (`analyst.py`):** `qwen2.5-coder:3b` (`think=None`) — fast single-table DuckDB SQL generation on 4 GB VRAM (`40.7 tok/s`).

## Setup & Usage

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run data-pipeline data/messy_data.csv
uv run python scripts/check_pipeline.py
uv run python scripts/check_executor.py
uv run python scripts/check_analyst.py
```

To run the executor with a saved plan (no Ollama required):

```bash
uv run python -m data_pipeline.executor data/messy_data.csv --plan docs/benchmark_outputs/qwen3_4b.json --output data/cleaned_messy_data.csv --report data/cleaning_report.json
```

To ask a natural-language question about the cleaned CSV (requires Ollama):

```bash
uv run python -m data_pipeline.analyst data/cleaned_messy_data.csv "total revenue by city excluding flagged rows" --html data/chart.html
```

To run the planner or benchmark (requires a local Ollama server and pulled models):

```bash
uv run python -m data_pipeline.planner
uv run python scripts/benchmark.py
```
