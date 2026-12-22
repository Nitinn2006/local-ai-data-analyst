import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from planner import create_cleaning_plan
from profiler import profiler_csv

MODELS = [
    ("qwen2.5-coder:3b", None),
    ("qwen3:4b", False),
    ("phi4-mini", None),
    ("huihui_ai/qwen3.5-abliterated:4B", False)
]

OUT_DIR = ROOT / "docs" / "benchmark_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_benchmark():
    report = profiler_csv(str(ROOT / "data" / "messy_data.csv"))
    results = []

    for model_name, think in MODELS:
        print(f"\nRunning {model_name}...")
        try:
            plan, response = create_cleaning_plan(report, model_name=model_name, think=think)

            total_s = (response.total_duration or 0) / 1e9
            load_s = (response.load_duration or 0) / 1e9
            eval_tokens = response.eval_count or 0
            eval_s = (response.eval_duration or 0) / 1e9
            tok_per_sec = (eval_tokens / eval_s) if eval_s > 0 else 0.0

            safe_name = model_name.replace(":", "_").replace("/", "_")
            out_file = OUT_DIR / f"{safe_name}.json"
            out_file.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

            results.append({
                "model": model_name,
                "schema": "Pass",
                "steps": len(plan.steps),
                "load_s": round(load_s, 2),
                "total_s": round(total_s, 2),
                "tokens": eval_tokens,
                "tok_per_sec": round(tok_per_sec, 1),
            })
            print(f"Saved -> {out_file.relative_to(ROOT)}")
        except Exception as e:
            results.append({
                "model": model_name,
                "schema": f"Fail ({type(e).__name__})",
                "steps": 0,
                "load_s": 0.0,
                "total_s": 0.0,
                "tokens": 0,
                "tok_per_sec": 0.0,
            })
            print(f"Error on {model_name}: {e}")
        finally:
            subprocess.run(
                ["ollama", "stop", model_name],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    print("\n| Model | Schema | Steps | Load (s) | Total (s) | Tokens | Tok/s |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        print(
            f"| {r['model']} | {r['schema']} | {r['steps']} | "
            f"{r['load_s']} | {r['total_s']} | {r['tokens']} | {r['tok_per_sec']} |"
        )


if __name__ == "__main__":
    run_benchmark()
