"""Smoke checks for Day 4 sandbox.py and analyst.py (no Ollama required)."""

import inspect
import json
import tempfile
from pathlib import Path

from data_pipeline.analyst import AnalysisQuery, ChartSpec, ask_dataset, format_schema_prompt, render_chart
from data_pipeline.sandbox import describe_csv, run_sql

ROOT = Path(__file__).resolve().parent.parent
CLEANED = ROOT / "data" / "cleaned_messy_data.csv"


def check_valid_queries_and_types() -> None:
    res = run_sql(
        CLEANED,
        "SELECT city, SUM(price * quantity) AS revenue "
        "FROM data WHERE _quality_flags IS NULL AND city IS NOT NULL "
        "GROUP BY city ORDER BY revenue DESC;",
    )
    assert res["ok"], res
    assert res["columns"] == ["city", "revenue"]
    assert res["row_count"] > 0
    json.dumps(res, allow_nan=False)

    # Dates, Decimal-like aggregates, NaN/Inf must serialize to strict JSON.
    res_types = run_sql(
        CLEANED,
        "SELECT MIN(order_date) AS first_date, "
        "SUM(CAST(price AS DECIMAL(18, 2))) AS dec_sum, "
        "0.0 / 0.0 AS nan_val, 1.0 / 0.0 AS inf_val "
        "FROM data",
    )
    assert res_types["ok"], res_types
    row = res_types["rows"][0]
    assert isinstance(row[0], str) and row[0].startswith("2026-01-05")
    assert isinstance(row[1], float)
    assert row[2] is None and row[3] is None
    json.dumps(res_types, allow_nan=False)


def check_keyword_guard_no_false_positives() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "events.csv"
        p.write_text(
            "created_at,updated_at,is_deleted,status\n"
            "2026-01-01,2026-01-02,false,Active\n"
            "2026-01-03,2026-01-04,true,Deleted\n",
            encoding="utf-8",
        )
        res = run_sql(
            p,
            "/* select non-deleted rows */\n"
            "SELECT created_at, updated_at, is_deleted -- drop comment ok\n"
            "FROM data WHERE status != 'Deleted' AND is_deleted = false",
        )
        assert res["ok"], res
        assert res["row_count"] == 1


def check_blocked_statements_and_engine_lock() -> None:
    blocked_queries = [
        "DROP TABLE data",
        "DELETE FROM data WHERE 1=1",
        "SELECT 1; DROP TABLE data",
        "COPY data TO 'evil.csv'",
        "CONNECT 'other.db'",
        "SET enable_external_access = true",
        "RESET memory_limit",
        "SELECT $$DROP TABLE data$$",
    ]
    for q in blocked_queries:
        res = run_sql(CLEANED, q)
        assert not res["ok"] and res["error_type"] == "blocked", (q, res)

    # Engine-level external access block must reject read_csv_auto / read_text inside SQL.
    ext = run_sql(CLEANED, f"SELECT * FROM read_csv_auto('{CLEANED.as_posix()}')")
    assert not ext["ok"] and ext["error_type"] == "sql_error", ext


def check_timeout_and_truncation() -> None:
    slow = run_sql(
        CLEANED,
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r WHERE n < 100000000) "
        "SELECT COUNT(*) FROM r",
        timeout_s=1.0,
    )
    assert not slow["ok"] and slow["error_type"] == "timeout", slow

    trunc = run_sql(CLEANED, "SELECT * FROM data", max_rows=5)
    assert trunc["ok"], trunc
    assert trunc["row_count"] == 5
    assert trunc["truncated"] is True


def check_retry_loop_and_charts() -> None:
    sig = inspect.signature(ask_dataset)
    assert sig.parameters["model_name"].default == "qwen2.5-coder:3b"
    assert sig.parameters["think"].default is None

    calls = {"n": 0}

    def fake_llm(messages: list[dict]) -> AnalysisQuery:
        calls["n"] += 1
        if calls["n"] == 1:
            return AnalysisQuery(
                sql="SELECT nonexistent_col FROM data",
                explanation="bad try",
                chart=None,
            )
        assert "nonexistent_col" in messages[-1]["content"]
        return AnalysisQuery(
            sql="SELECT city, SUM(price) AS total_price FROM data WHERE city IS NOT NULL GROUP BY city",
            explanation="sum price by city",
            chart=ChartSpec(kind="pie", x="city", y="total_price", title="Price share"),
        )

    out = ask_dataset(CLEANED, "price share by city", llm_fn=fake_llm, max_retries=2)
    assert out["ok"] and len(out["attempts"]) == 2
    assert out["attempts"][0]["ok"] is False and out["attempts"][1]["ok"] is True
    assert out["figure"] is not None and out["chart_warning"] is None

    # Scalar result skips chart automatically.
    scalar_res = {"ok": True, "columns": ["total"], "rows": [[100]], "row_count": 1, "truncated": False}
    fig, warn = render_chart(scalar_res, ChartSpec(kind="bar", x="total", title="bad"))
    assert fig is None and warn is not None

    # Invalid chart column drops chart cleanly.
    multi_res = {"ok": True, "columns": ["city", "total"], "rows": [["A", 1], ["B", 2]], "row_count": 2, "truncated": False}
    fig2, warn2 = render_chart(multi_res, ChartSpec(kind="bar", x="missing", y="total", title="bad"))
    assert fig2 is None and "missing" in (warn2 or "")

    # Histogram on <5 rows skipped cleanly.
    fig3, warn3 = render_chart(multi_res, ChartSpec(kind="histogram", x="total", title="hist"))
    assert fig3 is None and "Too few rows" in (warn3 or "")


def check_kaggle_style_edge_cases() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # cp1252 encoding + spaces/symbols in headers
        p = Path(tmp) / "kaggle.csv"
        p.write_bytes(
            '"Order Date","Unit Price ($)","City Name"\n'
            "2026-01-01,10.5,Café\n"
            "2026-01-02,20.0,München\n".encode("cp1252")
        )
        schema = describe_csv(p)
        prompt = format_schema_prompt(schema)
        assert '"Unit Price ($)"' in prompt and '"Order Date"' in prompt
        res = run_sql(p, 'SELECT "City Name", "Unit Price ($)" FROM data ORDER BY "Unit Price ($)" DESC')
        assert res["ok"], res
        assert res["rows"][0][0] == "München"

        # 35-column wide CSV with long text cell
        wide = Path(tmp) / "wide.csv"
        headers = ",".join(f"col_{i}" for i in range(35))
        long_val = "x" * 200
        rows = [",".join([long_val] + [str(i) for i in range(1, 35)]) for _ in range(5)]
        wide.write_text(headers + "\n" + "\n".join(rows) + "\n", encoding="utf-8")

        def wide_llm(messages: list[dict]) -> AnalysisQuery:
            # Wide tables must cap sample rows to 2 and truncate long values.
            assert "..." in messages[1]["content"]
            return AnalysisQuery(sql="SELECT COUNT(*) AS cnt FROM data", explanation="count", chart=None)

        out = ask_dataset(wide, "how many rows", llm_fn=wide_llm)
        assert out["ok"] and out["result"]["rows"] == [[5]]


if __name__ == "__main__":
    check_valid_queries_and_types()
    check_keyword_guard_no_false_positives()
    check_blocked_statements_and_engine_lock()
    check_timeout_and_truncation()
    check_retry_loop_and_charts()
    check_kaggle_style_edge_cases()
    print("All analyst & sandbox checks passed.")
