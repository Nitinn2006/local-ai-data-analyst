"""Natural-language analytics engine: DuckDB SQL generation, sandboxed retry loop, and Plotly charts."""

import argparse
import json
from pathlib import Path
from typing import Callable, Literal

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pydantic import BaseModel, Field

from .profiler import compute_token_budget
from .sandbox import describe_csv, run_sql


class ChartSpec(BaseModel):
    kind: Literal["bar", "line", "scatter", "histogram", "pie"]
    x: str = Field(description="Column name from the SQL result (or slice labels for pie)")
    y: str | None = Field(
        default=None,
        description="Numeric column name from the SQL result (required for pie/scatter, usually required for bar/line; omit for histogram)",
    )
    color: str | None = Field(default=None, description="Optional grouping column name")
    title: str = Field(description="Short chart title")


class AnalysisQuery(BaseModel):
    sql: str = Field(description="Single read-only DuckDB SELECT or WITH query against table data")
    explanation: str = Field(description="One-sentence plain-English explanation of what the query computes")
    chart: ChartSpec | None = Field(
        default=None,
        description="Chart spec matching columns returned by sql, or null for single-row scalar answers",
    )


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def format_schema_prompt(schema_info: dict) -> str:
    col_lines = [f'  - {_quote_ident(c["name"])}: {c["type"]}' for c in schema_info["columns"]]
    samples = json.dumps(schema_info["sample_rows"], ensure_ascii=False)
    extra = ""
    if any(c["name"] == "_quality_flags" for c in schema_info["columns"]):
        extra = (
            '\nNote: "_quality_flags" marks flagged outlier rows (null/empty means clean). '
            "Exclude flagged rows only when the user asks to."
        )
    return (
        f"Table name: data ({schema_info['row_count']} rows)\n"
        f"Columns (always double-quote names containing spaces or symbols):\n"
        + "\n".join(col_lines)
        + f"\nSample rows:\n{samples}{extra}"
    )


def _default_llm_call(
    messages: list[dict],
    model_name: str,
    think: bool | None,
) -> AnalysisQuery:
    from ollama import chat

    schema = AnalysisQuery.model_json_schema()
    prompt_chars = sum(len(m["content"]) for m in messages) + len(
        json.dumps(schema, separators=(",", ":"), ensure_ascii=False)
    )
    num_ctx, num_predict = compute_token_budget(prompt_chars, num_predict=512)

    extra = {"think": think} if think is not None else {}
    response = chat(
        model=model_name,
        messages=messages,
        format=schema,
        options={
            "temperature": 0,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
        **extra,
    )
    if getattr(response, "done_reason", None) == "length":
        raise RuntimeError(
            f"Analyst output was truncated (hit num_predict={num_predict}, num_ctx={num_ctx})."
        )
    return AnalysisQuery.model_validate_json(response.message.content)


def render_chart(
    result: dict,
    spec: ChartSpec | None,
) -> tuple[go.Figure | None, str | None]:
    if spec is None:
        return None, None
    if not result.get("ok"):
        return None, "Cannot render chart for a failed query."

    rows = result.get("rows", [])
    cols = result.get("columns", [])
    if not rows:
        return None, "No rows returned; skipped chart."
    if len(rows) <= 1:
        return None, "Single-row scalar result; skipped chart."

    missing = [
        c for c in (spec.x, spec.y, spec.color) if c is not None and c not in cols
    ]
    if missing:
        return None, f"Chart references column(s) missing from SQL result: {missing}"

    df = pd.DataFrame(rows, columns=cols)

    if spec.kind == "pie":
        if spec.y is None:
            return None, "Pie chart requires a numeric 'y' column for slice values."
        if not pd.api.types.is_numeric_dtype(df[spec.y]):
            return None, f"Pie chart value column '{spec.y}' is not numeric."
        return px.pie(df, names=spec.x, values=spec.y, color=spec.color, title=spec.title), None

    if spec.kind == "histogram":
        if not pd.api.types.is_numeric_dtype(df[spec.x]):
            return None, f"Histogram column '{spec.x}' is not numeric."
        if len(df) < 5:
            return None, "Too few rows (<5) for a meaningful histogram; skipped chart."
        return px.histogram(df, x=spec.x, color=spec.color, title=spec.title), None

    if spec.kind in {"bar", "line", "scatter"}:
        if spec.kind == "scatter" and spec.y is None:
            return None, "Scatter chart requires a 'y' column."
        fn = {"bar": px.bar, "line": px.line, "scatter": px.scatter}[spec.kind]
        return fn(df, x=spec.x, y=spec.y, color=spec.color, title=spec.title), None

    return None, f"Unsupported chart kind: {spec.kind}"


def ask_dataset(
    csv_path: str | Path,
    question: str,
    *,
    model_name: str = "qwen2.5-coder:3b",
    think: bool | None = None,
    max_retries: int = 2,
    timeout_s: float = 10.0,
    max_rows: int = 500,
    llm_fn: Callable[[list[dict]], AnalysisQuery] | None = None,
) -> dict:
    path = Path(csv_path)
    schema_info = describe_csv(path, sample_rows=3, max_cell_len=80)
    if len(schema_info["columns"]) > 15:
        schema_info["sample_rows"] = [
            {k: (v[:57] + "..." if isinstance(v, str) and len(v) > 60 else v) for k, v in row.items()}
            for row in schema_info["sample_rows"][:2]
        ]

    schema_prompt = format_schema_prompt(schema_info)
    system_prompt = (
        "You are a precise DuckDB SQL analyst.\n"
        "Write ONE read-only SELECT or WITH query against table `data` to answer the user's question.\n\n"
        "Rules:\n"
        "- Always double-quote column names that contain spaces, punctuation, or uppercase letters.\n"
        "- Never use DDL/DML (DROP, DELETE, INSERT, UPDATE, COPY, SET, etc.) or external file functions.\n"
        "- Set `chart` to null for single-row scalar answers (e.g., total revenue, row count, average price).\n"
        "- For `pie`, set `x` to category labels and `y` to the numeric values column.\n"
        "- Only use `histogram` on raw unaggregated numeric rows (never on GROUP BY summaries).\n"
        "- Return `chart.x` and `chart.y` using the exact column aliases returned by your SELECT.\n"
        "- Return valid JSON matching the required schema."
    )

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"{schema_prompt}\n\nQuestion: {question}",
        },
    ]

    call_llm = llm_fn or (lambda msgs: _default_llm_call(msgs, model_name, think))
    attempts: list[dict] = []
    last_query: AnalysisQuery | None = None
    last_result: dict = {"ok": False, "error": "No attempts run.", "error_type": "sql_error"}

    for attempt_num in range(1, max_retries + 2):
        query = call_llm(messages)
        last_query = query
        result = run_sql(path, query.sql, timeout_s=timeout_s, max_rows=max_rows)
        last_result = result
        attempts.append(
            {
                "attempt": attempt_num,
                "sql": query.sql,
                "ok": result["ok"],
                "error": result.get("error"),
                "error_type": result.get("error_type"),
            }
        )
        if result["ok"]:
            break
        if result.get("error_type") == "timeout":
            break
        if attempt_num <= max_retries:
            messages.append({"role": "assistant", "content": query.model_dump_json()})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous SQL failed ({result.get('error_type')}):\n"
                        f"{result.get('error')}\n"
                        "Fix the SQL query against table `data` and return valid JSON."
                    ),
                }
            )

    figure, chart_warning = (
        render_chart(last_result, last_query.chart) if last_result["ok"] and last_query else (None, None)
    )

    return {
        "question": question,
        "ok": last_result["ok"],
        "sql": last_query.sql if last_query else None,
        "explanation": last_query.explanation if last_query else None,
        "attempts": attempts,
        "result": last_result,
        "chart_spec": last_query.chart.model_dump() if last_query and last_query.chart else None,
        "chart_warning": chart_warning,
        "figure": figure,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a natural-language question about a CSV via DuckDB + Ollama.")
    parser.add_argument("csv_path", help="Path to CSV file")
    parser.add_argument("question", help="Natural-language question")
    parser.add_argument("--model", default="qwen2.5-coder:3b", help="Ollama model name")
    think_group = parser.add_mutually_exclusive_group()
    think_group.add_argument("--think", action="store_true", help="Pass think=True to Ollama")
    think_group.add_argument("--no-think", action="store_true", help="Pass think=False to Ollama (use for qwen3:4b)")
    parser.add_argument("--html", help="Optional path to save generated Plotly chart HTML")
    parser.add_argument("--timeout", type=float, default=10.0, help="SQL subprocess timeout in seconds")
    args = parser.parse_args()

    think: bool | None = True if args.think else (False if args.no_think else None)
    out = ask_dataset(
        args.csv_path,
        args.question,
        model_name=args.model,
        think=think,
        timeout_s=args.timeout,
    )

    fig = out.pop("figure")
    if fig is not None and args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(html_path))
        out["chart_html"] = str(html_path)

    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
