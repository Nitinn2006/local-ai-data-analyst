# Local LLM Planner Benchmark Report

## Objective
Evaluate local 3B–4.5B LLMs on consumer 4 GB VRAM hardware for structured data-cleaning planning (`src/data_pipeline/planner.py`) using a locked, dataset-agnostic audit prompt, deterministic full-column profiler flags, and Pydantic schema validation with column-name enum constraints.

## Test Environment & Setup
* **Hardware:** ASUS VivoBook 16X — Intel Core i5-12500H, NVIDIA GeForce RTX 2050 (4 GB VRAM), 16 GB RAM, 512 GB SSD (Windows 11)
* **Runtime:** Ollama (local), Python (`uv`), Pydantic v2 structured outputs (`build_plan_schema(columns)`)
* **Inference Settings:** `temperature=0`, `num_ctx=4096`, `num_predict=1024`, `repeat_penalty=1.1` (`think=False` passed for `qwen3:4b` and `huihui_ai/qwen3.5-abliterated:4B`)
* **Isolation:** Each model was unloaded via `ollama stop` between runs in `scripts/benchmark.py` for a clean VRAM state.
* **Test Dataset:** `data/messy_data.csv` (20 rows, 7 columns) containing **6 planted bug categories** (5 exact duplicates, real & fake nulls across 4 columns, currency text in `price` plus `9999999` outlier, mixed date formats in `order_date`, whitespace & inconsistent capitalisation in `city`, and invalid/outlier values `-5` & `600` in `quantity`) plus `order_id` (note: `order_id` values `105`–`109` are reused across different customers in the fixture).

---

## Results Summary (Post-Fix Profiler)

Re-run on `2026-12-23` after fixing `sample_rows`/`sample_values` key names, `keep_default_na=False` fake-null preservation, full-column deterministic flags, and column-enum validation.

| Model | Size (Ollama) | Schema | Bug Score | False Positives / Key Issues | Steps | Load (s) | Total (s) | Tokens | Tok/s | Raw Output |
| :--- | :---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`qwen3:4b`** (`think=False`) | 4.02B / 2.5 GB | Pass | **5.5 / 6** | **0** — missed real nulls (`price`, `status`); assumed `MM/DD/YYYY` in `details` | 10 | 5.97 | 51.67 | 729 | 16.6 | [JSON](./benchmark_outputs/qwen3_4b.json) |
| `huihui_ai/qwen3.5-abliterated:4B` (`think=False`) | 4.54B / 3.3 GB | Pass | **5.5 / 6** | **0** — omitted `city: replace_fake_nulls` & `price: flag_outliers` steps despite mentioning them in summary; missed `price` real null; suggested *"mode or median"* on text `status` | 8 | 10.07 | 49.17 | 683 | 18.6 | [JSON](./benchmark_outputs/huihui_ai_qwen3.5-abliterated_4B.json) |
| `qwen2.5-coder:3b` | 3B / 1.9 GB | Pass | **3.0 / 6** | **1** (`status: standardize_case`); omitted `drop_duplicates` from steps; missed `price` conversion/outlier, `city` whitespace & `'N/A'`, `status` nulls | 6 | 3.77 | 16.24 | 468 | 40.7 | [JSON](./benchmark_outputs/qwen2.5-coder_3b.json) |

### Retired / Pre-Fix Baseline
`phi4-mini` (3.8B / 2.5 GB) was removed locally and commented out in `scripts/benchmark.py` after the pre-fix run scored **2.0 / 6** (Pass, 4 steps, Load `6.44 s`, Total `33.42 s`, `376` tokens, `20.5 tok/s`; raw Python list in `dataset_summary`, targeted `order_id` instead of `ALL`, stopped early). Historical JSON remains at [phi4-mini.json](./benchmark_outputs/phi4-mini.json).

---

## Per-Bug Breakdown (Post-Fix Profiler)

| Planted Bug | `qwen3:4b` | `huihui_ai/qwen3.5-abliterated:4B` | `qwen2.5-coder:3b` |
| :--- | :---: | :---: | :---: |
| 1. 5 duplicate rows (`ALL`) | Pass (1.0) | Pass (1.0) | Missed (0.0 — summary only) |
| 2. Real & fake nulls (`customer_name`, `city`, `price`, `status`) | Partial (0.5 — both fake nulls, missed both real nulls) | Partial (0.5 — `customer_name` fake & `status` real; `city` `'N/A'` in summary only) | Partial (0.5 — `customer_name` fake & `price` real) |
| 3. Currency text in `price` (+ `9999999` outlier) | Pass (1.0 — both steps) | Pass (1.0 — conversion only; outlier in summary/details) | Missed (0.0) |
| 4. Mixed dates in `order_date` | Pass (1.0) | Pass (1.0) | Pass (1.0) |
| 5. Whitespace & case in `city` | Pass (1.0) | Pass (1.0) | Partial (0.5 — case only) |
| 6. Outliers in `quantity` (`-5`, `600`) | Pass (1.0 — 2 steps) | Pass (1.0) | Pass (1.0) |
| False positives / clean `order_id` | Clean (0) | Clean (0) | 1 FP (`status: standardize_case`) |
| **Total** | **5.5 / 6** | **5.5 / 6** | **3.0 / 6** |

---

## Key Findings

1. **Deterministic profiler flags dramatically lifted 4B models:** After fixing `sample_rows`/`sample_values`, preserving `"N/A"` with `keep_default_na=False`, and exposing full-column flags (`fake_null_examples`, `looks_numeric_text`, `has_mixed_date_formats`, `has_mixed_case`, `outlier_examples`, `negative_count`):
   - `qwen3:4b` jumped from 8 steps (with a hallucinated `price` whitespace claim and missed `customer_name` `'-'`, `city` `'N/A'`, `price` `9999999.0`) to **10 clean steps with 0 hallucinations**.
   - `huihui_ai/qwen3.5-abliterated:4B` improved from 5.0/6 to **5.5/6** (catching `customer_name` `'-'`, `city` mixed case, and `status` nulls).
   - `qwen2.5-coder:3b` remained inconsistent (**3.0/6**), mentioning duplicates in `dataset_summary` without emitting `drop_duplicates` and hallucinating mixed case on `status`.
2. **Summary-to-steps drop-off persists on 4B models:** Even with explicit flags, `qwen3:4b` missed both real `null_count > 0` steps (`price`, `status`), while `huihui_ai/qwen3.5-abliterated:4B` wrote `city` `'N/A'` and `price` `9999999.0` into `dataset_summary` without creating corresponding `steps`. `executor.py`'s `unaddressed_issues` check directly covers this gap transparently.
3. **Speed vs. fidelity on 4 GB VRAM:** `qwen2.5-coder:3b` (`1.9 GB`) ran fastest (`40.7 tok/s`, `16.24 s`), `huihui_ai/qwen3.5-abliterated:4B` (`3.3 GB`) finished in `49.17 s` (`18.6 tok/s`), and `qwen3:4b` (`2.5 GB`) finished in `51.67 s` (`16.6 tok/s`, `5.97 s` load — much faster than the earlier `25.85 s` cold load).
4. **Deterministic execution remains essential:** `qwen3:4b` still assumed `MM/DD/YYYY` for `'07/01/2026'` in free-text `details`, and `huihui_ai/qwen3.5-abliterated:4B` suggested *"mode or median"* on text column `status`. `src/data_pipeline/executor.py` therefore ignores LLM `details` and executes deterministic handlers keyed strictly by `CleaningStep.action` (with `sandbox.py` reserved for Day 4 subprocess execution of LLM-generated DuckDB SQL / Plotly code).

---

## Architectural Decision

**Selected default planner model:** `qwen3:4b` with `think=False`.

`qwen3:4b` and `huihui_ai/qwen3.5-abliterated:4B` tied at **5.5 / 6** with `0` false positives and nearly identical runtime (`51.67 s` vs `49.17 s`). `qwen3:4b` stays the default because it produced more complete executable `steps` (explicit `city: replace_fake_nulls` and `price: flag_outliers` steps instead of leaving them in prose), avoided suggesting *"median"* on text columns, uses less disk/memory (`2.5 GB` vs `3.3 GB`), and is a standard non-abliterated checkpoint. Real nulls missed by the planner (`price`, `status`) are surfaced in `executor.py`'s `unaddressed_issues` output.

### Note on Benchmarking Script
`scripts/benchmark.py` sanitises model tags with `model_name.replace(":", "_").replace("/", "_")` so namespaced Ollama tags such as `huihui_ai/qwen3.5-abliterated:4B` save cleanly on Windows without triggering missing-subdirectory `FileNotFoundError` crashes.
