"""Smoke checks for profiler_csv and planner schema/column validation (no Ollama required)."""

import inspect
import json
import tempfile
from pathlib import Path

from data_pipeline.planner import (
    CleaningPlan,
    CleaningStep,
    _compact_profile_json,
    build_plan_schema,
    create_cleaning_plan,
    validate_plan_columns,
)
from data_pipeline.profiler import compute_token_budget, profiler_csv

ROOT = Path(__file__).resolve().parent.parent


def check_messy_data() -> None:
    report = profiler_csv(str(ROOT / "data" / "messy_data.csv"))
    json.dumps(report, allow_nan=False)  # must be strict JSON (no NaN)
    assert "sample_rows" in report and "simple_rows" not in report
    assert report["file_info"] == {"rows": 20, "columns": 7, "duplicate_rows": 5}

    cols = report["column_info"]
    for name, stats in cols.items():
        if stats["dtype"] == "str":
            assert "sample_values" in stats and "simple_values" not in stats, name

    # Real vs fake nulls (pandas must not swallow "N/A" as NaN)
    assert cols["city"]["null_count"] == 0
    assert cols["city"]["fake_null_count"] == 1
    assert "N/A" in cols["city"]["fake_null_examples"]
    assert report["sample_rows"][4]["city"] == "N/A"
    assert report["sample_rows"][3]["price"] is None

    assert cols["customer_name"]["fake_null_count"] == 2
    assert "-" in cols["customer_name"]["fake_null_examples"]
    assert cols["status"]["null_count"] == 2
    assert cols["price"]["null_count"] == 1

    # Full-column deterministic signals (no head(5) blind spot)
    assert cols["city"]["has_whitespace_issues"] is True
    assert cols["city"]["has_mixed_case"] is True
    assert cols["price"]["looks_numeric_text"] is True
    assert 9999999.0 in cols["price"]["outlier_examples"]
    assert cols["order_date"]["has_mixed_date_formats"] is True
    assert cols["quantity"]["min"] == -5.0
    assert cols["quantity"]["max"] == 600.0
    assert cols["quantity"]["negative_count"] == 1


def check_edge_cases() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        empty_csv = Path(tmp) / "empty.csv"
        empty_csv.write_text("id, name \n", encoding="utf-8")
        report = profiler_csv(str(empty_csv))
        assert report["file_info"]["rows"] == 0
        assert report["file_info"]["columns_with_whitespace"] == [" name "]
        assert report["column_info"]["id"]["null_pct"] == 0.0
        assert report["sample_rows"] == []

        cp1252_csv = Path(tmp) / "latin.csv"
        cp1252_csv.write_bytes("city,amount\nCafé,100\nMünchen,200\n".encode("cp1252"))
        latin_report = profiler_csv(str(cp1252_csv))
        assert latin_report["file_info"]["rows"] == 2
        assert latin_report["sample_rows"][0]["city"] == "Café"


def check_planner_validation() -> None:
    sig = inspect.signature(create_cleaning_plan)
    assert sig.parameters["model_name"].default == "qwen3:4b"
    assert sig.parameters["think"].default is False

    wide_profile = {
        "file_info": {"rows": 100, "columns": 12, "duplicate_rows": 0},
        "column_info": {f"c{i}": {} for i in range(12)},
        "sample_rows": [{"c0": str(i)} for i in range(5)],
    }
    compact_text = _compact_profile_json(wide_profile)
    assert "\n" not in compact_text
    assert len(json.loads(compact_text)["sample_rows"]) == 2

    # Dynamic token budget snaps to coarse buckets and fails loudly above max_ctx.
    assert compute_token_budget(4000, num_predict=1024) == (4096, 1024)
    assert compute_token_budget(10000, num_predict=4096) == (8192, 4096)
    assert compute_token_budget(30000, num_predict=2048) == (16384, 2048)
    try:
        compute_token_budget(60000, num_predict=4096)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError when prompt exceeds max_ctx")

    columns = ["city", "price"]
    schema = build_plan_schema(columns)
    assert schema["$defs"]["CleaningStep"]["properties"]["column"]["enum"] == [
        "ALL",
        "city",
        "price",
    ]

    good = CleaningPlan(
        dataset_summary="Minor issues.",
        steps=[
            CleaningStep(column="ALL", issue="dups", action="drop_duplicates", details="drop"),
            CleaningStep(column="city", issue="ws", action="strip_whitespace", details="strip"),
        ],
    )
    validate_plan_columns(good, set(columns))

    bad = CleaningPlan(
        dataset_summary="Bad col.",
        steps=[
            CleaningStep(column="missing_col", issue="x", action="other", details="y"),
        ],
    )
    try:
        validate_plan_columns(bad, set(columns))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for unknown column")


if __name__ == "__main__":
    check_messy_data()
    check_edge_cases()
    check_planner_validation()
    print("All checks passed.")
