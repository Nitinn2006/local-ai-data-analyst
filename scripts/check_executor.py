"""Smoke checks for executor.py across messy_data.csv and synthetic edge-case CSVs."""

import tempfile
from pathlib import Path

import pandas as pd

from data_pipeline.executor import execute_cleaning_plan
from data_pipeline.planner import CleaningPlan, CleaningStep

ROOT = Path(__file__).resolve().parent.parent


def _step(col: str, action: str, issue: str = "test") -> CleaningStep:
    return CleaningStep(column=col, issue=issue, action=action, details=issue)


def check_messy_data_with_qwen3_plan() -> None:
    plan = CleaningPlan.model_validate_json(
        (ROOT / "docs" / "benchmark_outputs" / "qwen3_4b.json").read_text(encoding="utf-8")
    )
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "cleaned.csv"
        report = execute_cleaning_plan(ROOT / "data" / "messy_data.csv", out, plan)
        assert out.exists()
        assert report["rows_before"] == 20
        assert report["rows_after"] == 15
        assert report["rows_dropped"] == 5
        assert all(c["passed"] for c in report["verification_checks"]), report["verification_checks"]

        df = pd.read_csv(out, dtype=str, keep_default_na=False)
        assert "1500" in df["price"].tolist()
        assert "450" in df["price"].tolist()
        assert "2026-01-05" in df["order_date"].tolist()
        assert "2026-01-07" in df["order_date"].tolist()
        assert "2026-04-18" in df["order_date"].tolist()
        assert "2026-12-01" in df["order_date"].tolist()
        assert "2026-05-01" not in df["order_date"].tolist()
        assert " kanpur " not in df["city"].tolist()
        assert "KANPUR" not in df["city"].tolist()
        # quantity had no convert_to_numeric step, yet flag_outliers must still catch -5 and 600
        flags = " ".join(df["_quality_flags"].tolist())
        assert "quantity:negative" in flags
        assert "quantity:iqr_high" in flags
        # Verify remaining unaddressed planner misses are reported honestly
        unaddressed = "\n".join(report["unaddressed_issues"])
        assert "price" in unaddressed and "missing" in unaddressed
        assert "status" in unaddressed and "missing" in unaddressed


def check_canonical_case_and_tie_breaker() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "case.csv"
        out = Path(tmp) / "out.csv"
        src.write_text(
            "city,brand,email\n"
            "Kanpur,iPhone,alice@acme.com\n"
            "Kanpur,McDonald,bob@acme.com\n"
            "kanpur,USA,carol@acme.com\n"
            "kanpur,O'Brien,dave@acme.com\n",
            encoding="utf-8",
        )
        plan = CleaningPlan(
            dataset_summary="case",
            steps=[_step("city", "standardize_case"), _step("brand", "standardize_case")],
        )
        execute_cleaning_plan(src, out, plan)
        df = pd.read_csv(out, dtype=str, keep_default_na=False)
        # Tied 2 vs 2: mixed/title-cased "Kanpur" beats "kanpur"
        assert set(df["city"]) == {"Kanpur"}
        # Acronyms and mixed names stay untouched
        assert set(df["brand"]) == {"iPhone", "McDonald", "USA", "O'Brien"}


def check_date_order_inference_and_warning() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "us_dates.csv"
        out = Path(tmp) / "us_out.csv"
        src.write_text("dt\n01/25/2026\n02/03/2026\n", encoding="utf-8")
        plan = CleaningPlan(dataset_summary="us", steps=[_step("dt", "parse_dates")])
        report = execute_cleaning_plan(src, out, plan, dayfirst=True)
        df = pd.read_csv(out, dtype=str, keep_default_na=False)
        assert df["dt"].tolist() == ["2026-01-25", "2026-02-03"]
        assert not report["execution_log"][0]["warnings"]

        amb_src = Path(tmp) / "amb.csv"
        amb_out = Path(tmp) / "amb_out.csv"
        amb_src.write_text("dt\n07/01/2026\n08/02/2026\n", encoding="utf-8")
        amb_report = execute_cleaning_plan(amb_src, amb_out, plan, dayfirst=True)
        amb_df = pd.read_csv(amb_out, dtype=str, keep_default_na=False)
        assert amb_df["dt"].tolist() == ["2026-01-07", "2026-02-08"]
        assert any("Ambiguous" in w for w in amb_report["execution_log"][0]["warnings"])


def check_negative_values_not_overflagged() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "pnl.csv"
        out = Path(tmp) / "out.csv"
        src.write_text("profit_loss\n-100\n-50\n10\n20\n30\n", encoding="utf-8")
        plan = CleaningPlan(dataset_summary="pnl", steps=[_step("profit_loss", "flag_outliers")])
        report = execute_cleaning_plan(src, out, plan)
        assert report["flagged_rows"] == 0
        assert any("skipped negative flag" in w for w in report["execution_log"][0]["warnings"])


def check_rollbacks_and_mixed_currencies() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "bad.csv"
        out = Path(tmp) / "out.csv"
        src.write_text(
            "name,amount,status\n"
            "Alice,$100,ok\n"
            "Bob,₹200,\n"
            "Carol,$300,ok\n",
            encoding="utf-8",
        )
        plan = CleaningPlan(
            dataset_summary="bad",
            steps=[
                _step("name", "convert_to_numeric"),
                _step("amount", "convert_to_numeric"),
                _step("status", "handle_missing"),
                _step("ALL", "other", "manual check"),
            ],
        )
        report = execute_cleaning_plan(src, out, plan, missing_text="unknown")
        by_key = {(e["column"], e["action"]): e for e in report["execution_log"]}
        assert by_key[("name", "convert_to_numeric")]["status"] == "rolled_back"
        assert by_key[("amount", "convert_to_numeric")]["status"] == "rolled_back"
        assert by_key[("ALL", "other")]["status"] == "skipped"
        # status blank "" loaded as pd.NA and filled cleanly without replace_fake_nulls
        df = pd.read_csv(out, dtype=str, keep_default_na=False)
        assert df["name"].tolist() == ["Alice", "Bob", "Carol"]
        assert df["amount"].tolist() == ["$100", "₹200", "$300"]
        assert df["status"].tolist() == ["ok", "Unknown", "ok"]


def check_dedup_after_normalization() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "dups.csv"
        out = Path(tmp) / "out.csv"
        src.write_text(
            "order_date,price,city\n"
            "07/01/2026,\"₹1,500\", kanpur \n"
            "2026-01-07,1500,KANPUR\n",
            encoding="utf-8",
        )
        plan = CleaningPlan(
            dataset_summary="dups",
            steps=[
                _step("ALL", "drop_duplicates"),
                _step("order_date", "parse_dates"),
                _step("price", "convert_to_numeric"),
                _step("city", "strip_whitespace"),
                _step("city", "standardize_case"),
            ],
        )
        report = execute_cleaning_plan(src, out, plan)
        assert report["rows_after"] == 1
        assert report["rows_dropped"] == 1


def check_overwrite_guard_and_empty() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "empty.csv"
        out = Path(tmp) / "out.csv"
        src.write_text("a,b\n", encoding="utf-8")
        empty_plan = CleaningPlan(dataset_summary="empty", steps=[])
        try:
            execute_cleaning_plan(src, src, empty_plan)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError when output == input")

        report = execute_cleaning_plan(src, out, empty_plan)
        assert report["rows_before"] == 0 and report["rows_after"] == 0


def check_empty_rows_and_auto_augment() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "gaps.csv"
        out = Path(tmp) / "out.csv"
        src.write_text(
            "city,phone,amount,status\n"
            " Kanpur ,9876543210,100,Active\n"
            ",,,\n"
            " , , , \n"
            "kanpur,+91 9876543211,200,N/A\n"
            "KANPUR,9876543212,150,Active\n"
            "Kanpur,9876543213,1000000,Active\n"
            "Kanpur,9876543214,120,Active\n"
            "Kanpur,9876543215,110,Active\n"
            "Kanpur,9876543216,130,Active\n",
            encoding="utf-8",
        )
        # Only pass amount conversion; auto_augment must fill whitespace, case, fake nulls,
        # and amount outlier flag—while leaving phone as text (no convert_to_numeric / outlier flag).
        plan = CleaningPlan(
            dataset_summary="partial",
            steps=[_step("amount", "convert_to_numeric")],
        )
        report = execute_cleaning_plan(src, out, plan, auto_augment=True)
        assert report["before_summary"]["file_info"]["empty_rows"] == 2
        assert "empty_rows" not in report["after_summary"]["file_info"]
        assert report["rows_after"] == 7
        assert all(c["passed"] for c in report["verification_checks"]), report["verification_checks"]

        sources = {(e["column"], e["action"]): e["source"] for e in report["execution_log"]}
        assert sources[("ALL", "drop_empty_rows")] == "builtin"
        assert sources[("amount", "convert_to_numeric")] == "plan"
        assert sources[("city", "strip_whitespace")] == "auto_augment"
        assert sources[("city", "standardize_case")] == "auto_augment"
        assert sources[("status", "replace_fake_nulls")] == "auto_augment"
        assert sources[("amount", "flag_outliers")] == "auto_augment"
        assert ("phone", "convert_to_numeric") not in sources
        assert ("phone", "flag_outliers") not in sources

        df = pd.read_csv(out, dtype=str, keep_default_na=False)
        assert set(df["city"]) == {"Kanpur"}
        assert "N/A" not in df["status"].tolist()
        assert "+91 9876543211" in df["phone"].tolist()
        assert any("amount:iqr_high" in f for f in df["_quality_flags"].tolist())


if __name__ == "__main__":
    check_messy_data_with_qwen3_plan()
    check_canonical_case_and_tie_breaker()
    check_date_order_inference_and_warning()
    check_negative_values_not_overflagged()
    check_rollbacks_and_mixed_currencies()
    check_dedup_after_normalization()
    check_overwrite_guard_and_empty()
    check_empty_rows_and_auto_augment()
    print("All executor checks passed.")
