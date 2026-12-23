# Data Pipeline

Local CSV profiler and Ollama-backed data-cleaning planner using Pydantic structured outputs.

## Structure

- `src/data_pipeline/profiler.py` — Deterministic CSV profiler (`profiler_csv`) that detects nulls, fake nulls (without pandas NA coercion), duplicates, whitespace, mixed case, currency/numeric-text columns, mixed date formats, negative values, and IQR outliers across the full column.
- `src/data_pipeline/planner.py` — Structured cleaning planner (`create_cleaning_plan`) using Ollama + Pydantic (`CleaningPlan`) with column-name enum constraints and post-parse validation.
- `src/data_pipeline/executor.py` — Deterministic `CleaningPlan` executor (`execute_cleaning_plan`) with safe action ordering, per-step rollback, coercion-loss guards, atomic CSV writes, and before/after profiling diff. (`sandbox.py` is reserved for Day 4 isolated execution of LLM-generated DuckDB SQL / Plotly code.)
- `scripts/benchmark.py` — Benchmarks local Ollama models against `data/messy_data.csv` and saves JSON outputs under `docs/benchmark_outputs/`.
- `scripts/check_pipeline.py` — Assert-based smoke check for the profiler and planner validation logic (no Ollama required).
- `scripts/check_executor.py` — Assert-based smoke checks for the executor across `messy_data.csv` and synthetic edge-case CSVs.
- `docs/model_benchmark_report.md` — Model comparison report on 4 GB VRAM hardware.

## Setup & Usage

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run data-pipeline data/messy_data.csv
uv run python scripts/check_pipeline.py
uv run python scripts/check_executor.py
```

To run the executor with a saved plan (no Ollama required):

```bash
uv run python -m data_pipeline.executor data/messy_data.csv --plan docs/benchmark_outputs/qwen3_4b.json --output data/cleaned_messy_data.csv --report data/cleaning_report.json
```

To run the planner or benchmark (requires a local Ollama server and pulled models):

```bash
uv run python -m data_pipeline.planner
uv run python scripts/benchmark.py
```
