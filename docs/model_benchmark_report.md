# Local LLM Planner Benchmark Report

## Objective
Evaluate three 3B–4B local LLMs on consumer 4 GB VRAM hardware for structured data-cleaning planning (`src/planner.py`) using a locked, dataset-agnostic audit prompt and Pydantic schema validation.

## Test Environment & Setup
* **Hardware:** ASUS VivoBook 16X — Intel Core i5-12500H, NVIDIA GeForce RTX 2050 (4 GB VRAM), 16 GB RAM, 512 GB SSD (Windows 11)
* **Runtime:** Ollama (local), Python (`uv`), Pydantic v2 structured outputs (`format=CleaningPlan.model_json_schema()`)
* **Inference Settings:** `temperature=0`, `num_ctx=4096`, `num_predict=1024`, `repeat_penalty=1.1`
* **Isolation:** Each model was unloaded via `ollama stop` between runs to ensure a clean VRAM state.
* **Test Dataset:** `data/messy_data.csv` (20 rows, 7 columns) containing **6 planted data quality bugs** (5 exact duplicates, real & fake nulls, currency text in `price`, mixed date formats in `order_date`, whitespace & inconsistent casing in `city`, and invalid/outlier values in `quantity`) plus one clean ID column (`order_id`).

---

## Results Summary

| Model | Schema | Bug Score | False Positives / Rule Breaks | Steps | Load (s) | Total (s) | Tokens | Tok/s | Raw Output |
| :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`qwen3:4b` (`think=False`)** | Pass | **5.5 / 6** | **0** (clean `order_id` omitted; used `column="ALL"`) | 8 | 25.85 | 78.55 | 608 | 14.5 | [JSON](./benchmark_outputs/qwen3_4b.json) |
| `qwen2.5-coder:3b` | Pass | **3.0 / 6** | Dropped `price` conversion from steps; missed `city` & `quantity`; raw JSON keys in `details` | 8 | 3.86 | 20.83 | 563 | 35.6 | [JSON](./benchmark_outputs/qwen2.5-coder_3b.json) |
| `phi4-mini` | Pass | **2.0 / 6** | Dumped raw Python list into `dataset_summary`; targeted `order_id` instead of `ALL`; stopped early | 4 | 6.44 | 33.42 | 376 | 20.5 | [JSON](./benchmark_outputs/phi4-mini.json) |

---

## Key Findings

1. **Schema validity does not guarantee reasoning accuracy:** All three models passed strict Pydantic JSON validation, yet accuracy ranged from 2.0/6 to 5.5/6. `phi4-mini` even placed a stringified Python list-of-dicts inside `dataset_summary`, which passed type checking (`str`) despite breaking semantic expectations.
2. **Counter reading vs. sample reasoning:** `qwen2.5-coder:3b` reliably caught issues backed by explicit numeric counters (`duplicate_rows`, `null_count`, `fake_null_count`), but struggled when bugs had to be inferred from `sample_rows` (`₹1,500`, `' kanpur '`, `-5`). `qwen3:4b` accurately diagnosed every sample-level issue with concrete evidence in `details`, missing only `replace_fake_nulls`.
3. **Speed vs. quality on 4 GB VRAM:** `qwen2.5-coder:3b` (~2.1 GB) fit completely inside 4 GB VRAM and ran at `35.6 tok/s`, whereas `qwen3:4b` experienced partial VRAM spillover at `num_ctx=4096`, dropping to `14.5 tok/s` with a `25.85 s` cold load.
4. **Domain nuance caught during audit:** `qwen3:4b` assumed `MM/DD/YYYY` for `'07/01/2026'`, confirming that ambiguous date parsing must be enforced deterministically in the execution layer rather than left to LLM guesses.

---

## Architectural Decision

**Selected default planner model:** `qwen3:4b` with `think=False`.

In a batch local data-cleaning pipeline, waiting ~50–75 seconds once per dataset is an acceptable trade-off over a 20-second model that misses half the data bugs. Keeping the model warm in memory eliminates the `25.85 s` cold-load overhead on subsequent runs, and the remaining `replace_fake_nulls` gap (0.5/6) will be covered deterministically in the cleaning executor.
