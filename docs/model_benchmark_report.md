# Local LLM Planner Benchmark Report

## Objective
Evaluate four 3B–4.5B local LLMs on consumer 4 GB VRAM hardware for structured data-cleaning planning (`src/data_pipeline/planner.py`) using a locked, dataset-agnostic audit prompt and Pydantic schema validation.

> [!NOTE]
> These saved outputs were recorded against the **pre-fix profiler** (which had `simple_rows`/`simple_values` typos instead of `sample_rows`/`sample_values` and let `pd.read_csv()` silently convert `"N/A"` into `NaN`). Re-run `scripts/benchmark.py` before comparing new model scores against this table.

## Test Environment & Setup
* **Hardware:** ASUS VivoBook 16X — Intel Core i5-12500H, NVIDIA GeForce RTX 2050 (4 GB VRAM), 16 GB RAM, 512 GB SSD (Windows 11)
* **Runtime:** Ollama (local), Python (`uv`), Pydantic v2 structured outputs (`format=CleaningPlan.model_json_schema()`)
* **Inference Settings:** `temperature=0`, `num_ctx=4096`, `num_predict=1024`, `repeat_penalty=1.1` (`think=False` passed for `qwen3:4b`)
* **Isolation:** Each model was unloaded via `ollama stop` between runs in `scripts/benchmark.py` for a clean VRAM state.
* **Test Dataset:** `data/messy_data.csv` (20 rows, 7 columns) containing **6 planted data quality bugs** (5 exact duplicates, real & fake nulls, currency text in `price`, mixed date formats in `order_date`, whitespace & inconsistent capitalisation in `city`, and invalid/outlier values in `quantity`) plus one clean ID column (`order_id`).

---

## Results Summary

| Model | Size (Ollama) | Schema | Bug Score | False Positives / Key Issues | Steps | Load (s) | Total (s) | Tokens | Tok/s | Raw Output |
| :--- | :---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`qwen3:4b`** (`think=False`) | 4.02B / 2.5 GB | Pass | **5.5 / 6** | **0** — missed `replace_fake_nulls`; assumed `MM/DD/YYYY` | 8 | 25.85 | 78.55 | 608 | 14.5 | [JSON](./benchmark_outputs/qwen3_4b.json) |
| `huihui_ai/qwen3.5-abliterated:4B` | 4.54B / 3.3 GB | Pass | **5.0 / 6** | **0** — missed `standardize_case` & `replace_fake_nulls`; suggested median on text | 7 | Pending | Pending | Pending | Pending | [JSON](./benchmark_outputs/huihui_ai_qwen3.5-abliterated_4B.json) |
| `qwen2.5-coder:3b` | 3B / 1.9 GB | Pass | **3.0 / 6** | Dropped `price` conversion from steps; missed `city` & `quantity`; raw JSON keys in `details` | 8 | 3.86 | 20.83 | 563 | 35.6 | [JSON](./benchmark_outputs/qwen2.5-coder_3b.json) |
| `phi4-mini` | 3.8B / 2.5 GB | Pass | **2.0 / 6** | Raw Python list in `dataset_summary`; targeted `order_id` instead of `ALL`; stopped early | 4 | 6.44 | 33.42 | 376 | 20.5 | [JSON](./benchmark_outputs/phi4-mini.json) |

*Note: `huihui_ai/qwen3.5-abliterated:4B` timing fields (`Load`, `Total`, `Tokens`, `Tok/s`) are marked `Pending` until copied from the terminal benchmark output.*

---

## Per-Bug Breakdown

| Planted Bug | `qwen3:4b` | `huihui_ai/qwen3.5-abliterated:4B` | `qwen2.5-coder:3b` | `phi4-mini` |
| :--- | :---: | :---: | :---: | :---: |
| 1. 5 duplicate rows (`ALL`) | Pass (1.0) | Pass (1.0) | Pass (1.0) | Partial (0.5 — `order_id`) |
| 2. Real & fake nulls | Partial (0.5) | Partial (0.5) | Pass (1.0) | Partial (0.5 — `city` only) |
| 3. Currency text in `price` | Pass (1.0) | Pass (1.0) | Missed (0.0) | Pass (1.0) |
| 4. Mixed dates in `order_date` | Pass (1.0) | Pass (1.0) | Pass (1.0) | Missed (0.0) |
| 5. Whitespace & case in `city` | Pass (1.0) | Partial (0.5) | Missed (0.0) | Missed (0.0) |
| 6. Outliers in `quantity` (`-5`) | Pass (1.0) | Pass (1.0) | Missed (0.0) | Missed (0.0) |
| Clean ID column (`order_id`) | Clean | Clean | Clean | False positive target |
| **Total** | **5.5 / 6** | **5.0 / 6** | **3.0 / 6** | **2.0 / 6** |

---

## Key Findings

1. **Schema validity alone does not reflect reasoning quality:** All four models passed strict Pydantic JSON validation, yet bug-detection accuracy ranged from `2.0 / 6` to `5.5 / 6`. `phi4-mini` dumped a stringified Python list-of-dicts into `dataset_summary`, which passed type checking (`str`) despite failing semantic expectations.
2. **Counter reading vs. sample reasoning:** `qwen2.5-coder:3b` caught every issue backed by explicit integer counters (`duplicate_rows`, `null_count`, `fake_null_count`), actually outscoring the larger models on Bug 2, but missed issues that required reading `sample_rows` (`₹1,500`, `' kanpur '`, `-5`). `qwen3:4b` caught every sample-level issue with concrete evidence in `details`, missing only `replace_fake_nulls`.
3. **Strong runner-up with subtle text-imputation & footprint drawbacks:** `huihui_ai/qwen3.5-abliterated:4B` correctly inferred `DD/MM/YYYY` for `order_date`, omitted `order_id`, and caught `price` and `quantity`. However, it missed `standardize_case` and `replace_fake_nulls`, suggested replacing nulls with a **"median"** on categorical text columns (`city`, `status`), produced minor formatting glitches (`(₹, , Rs)` and non-ASCII hyphens/quotes), and carries extra multimodal (vision/tools/thinking) weights at `3.3 GB` on disk compared to `2.5 GB` for `qwen3:4b`. Because it is an abliterated community checkpoint without standard safety optimisation, it is also less suitable as a default pipeline dependency.
4. **Speed vs. accuracy on 4 GB VRAM:** `qwen2.5-coder:3b` (`1.9 GB`) likely fits comfortably inside 4 GB VRAM and ran at `35.6 tok/s`, whereas `qwen3:4b` (`2.5 GB`) likely experienced partial VRAM spillover at `num_ctx=4096`, dropping to `14.5 tok/s` with a `25.85 s` cold load.
5. **Deterministic guardrails remain essential:** `qwen3:4b` assumed `MM/DD/YYYY` for `'07/01/2026'`, while `huihui_ai/qwen3.5-abliterated:4B` emitted non-ASCII hyphens (`YYYY‑MM‑DD`) and suggested numeric imputation on text columns. Day 3's deterministic executor (`src/data_pipeline/executor.py`) should therefore enforce deterministic rules (e.g., inferred/configurable `dayfirst`, safe missing-value policies, and fake-null normalisation) rather than executing LLM `details` literally (`sandbox.py` is reserved for Day 4 subprocess execution of LLM-generated SQL/Python).
6. **Audit corrections on `qwen3:4b` output and fixture data:** Reviewing [qwen3_4b.json](./benchmark_outputs/qwen3_4b.json) against the actual profile shows the `5.5 / 6` score was generous on Bug 2 and missed subtle defects: `qwen3:4b` missed `customer_name` fake nulls (`"-"` × 2), missed `status` real nulls (2 rows / 10%), missed the `price` outlier (`9999999`, outside `head(5)`), and hallucinated *"whitespace issues"* on `price` in `dataset_summary` without adding a corresponding step. Additionally, `data/messy_data.csv` reuses `order_id` values (`105`–`109`) across different customers.

---

## Architectural Decision

**Selected default planner model:** `qwen3:4b` with `think=False`.

In a batch local data-cleaning pipeline, waiting ~50–79 seconds per uploaded CSV is an acceptable trade-off over a faster 20-second model that misses half the data bugs or a larger abliterated multimodal model (`3.3 GB`) with slightly lower accuracy (`5.0 / 6`) and weaker text-imputation advice. Keeping `qwen3:4b` warm in memory avoids repeating the `25.85 s` cold-load overhead on follow-up runs, and the remaining `replace_fake_nulls` gap (`0.5 / 6`) will be handled deterministically in `src/data_pipeline/executor.py`.

### Note on Benchmarking Script
`scripts/benchmark.py` sanitises model tags with `model_name.replace(":", "_").replace("/", "_")` so namespaced Ollama tags such as `huihui_ai/qwen3.5-abliterated:4B` save cleanly on Windows without triggering missing-subdirectory `FileNotFoundError` crashes.
