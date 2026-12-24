"""Deterministic CleaningPlan executor with rollback, atomic writes, and before/after diff."""

import argparse
import json
import os
import re
import tempfile
import warnings
from pathlib import Path
from typing import Literal

import pandas as pd

from .planner import (
    CleaningPlan,
    CleaningStep,
    build_deterministic_gap_steps,
    validate_plan_columns,
)
from .profiler import (
    _CURRENCY_NOISE_RE,
    FAKE_NULLS,
    iqr_bounds,
    profiler_csv,
    read_raw_csv,
)

ACTION_PRIORITY: dict[str, int] = {
    "strip_whitespace": 1,
    "replace_fake_nulls": 2,
    "standardize_case": 3,
    "convert_to_numeric": 4,
    "parse_dates": 5,
    "drop_duplicates": 6,
    "handle_missing": 7,
    "flag_outliers": 8,
    "other": 9,
}

_CURRENCY_SYMBOLS = ("₹", "$", "€", "£")
_SHORT_DATE_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$")
_SPACE_BEFORE_COMMA_RE = re.compile(r"\s+,")
_FLAGS_COL = "_quality_flags"


def _changed_count(before: pd.Series, after: pd.Series) -> int:
    b_na, a_na = before.isna(), after.isna()
    diff_na = b_na != a_na
    both_present = ~b_na & ~a_na
    diff_val = pd.Series(False, index=before.index)
    if both_present.any():
        diff_val.loc[both_present] = (
            before[both_present].astype(str) != after[both_present].astype(str)
        )
    return int((diff_na | diff_val).sum())


def _append_flag(df: pd.DataFrame, mask: pd.Series, label: str) -> int:
    if not mask.any():
        return 0
    if _FLAGS_COL not in df.columns:
        df[_FLAGS_COL] = pd.Series(pd.NA, index=df.index, dtype="object")
    for idx in df.index[mask]:
        existing = df.at[idx, _FLAGS_COL]
        if pd.isna(existing) or existing == "":
            df.at[idx, _FLAGS_COL] = label
        else:
            parts = str(existing).split(";")
            if label not in parts:
                df.at[idx, _FLAGS_COL] = f"{existing};{label}"
    return int(mask.sum())


def _infer_dayfirst(values: pd.Series, default_dayfirst: bool) -> tuple[bool, str | None]:
    saw_dayfirst = False
    saw_monthfirst = False
    ambiguous_example: str | None = None

    for val in values.dropna().astype(str).unique():
        m = _SHORT_DATE_RE.match(val.strip())
        if not m:
            continue
        first, second = int(m.group(1)), int(m.group(2))
        if first > 12 and second <= 12:
            saw_dayfirst = True
        elif second > 12 and first <= 12:
            saw_monthfirst = True
        elif first != second and ambiguous_example is None:
            ambiguous_example = val.strip()

    if saw_dayfirst and saw_monthfirst:
        return (
            default_dayfirst,
            f"Conflicting dayfirst/monthfirst date evidence; used default dayfirst={default_dayfirst}.",
        )
    if saw_dayfirst:
        return True, None
    if saw_monthfirst:
        return False, None
    if ambiguous_example is not None:
        return (
            default_dayfirst,
            f"Ambiguous numeric dates (e.g. '{ambiguous_example}'); assumed dayfirst={default_dayfirst}.",
        )
    return default_dayfirst, None


def _canonical_case_map(values: pd.Series) -> dict[str, str]:
    non_null = [v for v in values.dropna() if isinstance(v, str)]
    counts: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    groups: dict[str, list[str]] = {}

    for idx, v in enumerate(non_null):
        counts[v] = counts.get(v, 0) + 1
        first_seen.setdefault(v, idx)
        key = v.strip().lower()
        bucket = groups.setdefault(key, [])
        if v not in bucket:
            bucket.append(v)

    mapping: dict[str, str] = {}
    for variants in groups.values():
        if len(variants) <= 1:
            continue
        # Prefer higher frequency, then mixed/title casing over all-lower/all-upper, then first seen.
        winner = max(
            variants,
            key=lambda v: (counts[v], not v.islower() and not v.isupper(), -first_seen[v]),
        )
        for v in variants:
            if v != winner:
                mapping[v] = winner
    return mapping


def _apply_strip_whitespace(df: pd.DataFrame, step: CleaningStep, _opts: dict) -> dict:
    col = step.column
    s = df[col]
    if pd.api.types.is_numeric_dtype(s.dtype):
        return {"status": "skipped", "cells_changed": 0, "warnings": ["Column is already numeric."]}
    before = s.copy()
    after = s.map(lambda v: v.strip() if isinstance(v, str) else v)
    changed = _changed_count(before, after)
    df[col] = after
    return {"status": "applied", "cells_changed": changed, "warnings": []}


def _apply_replace_fake_nulls(df: pd.DataFrame, step: CleaningStep, _opts: dict) -> dict:
    col = step.column
    s = df[col]
    if pd.api.types.is_numeric_dtype(s.dtype):
        return {"status": "skipped", "cells_changed": 0, "warnings": ["Column is already numeric."]}
    before = s.copy()
    after = s.map(
        lambda v: pd.NA
        if isinstance(v, str) and v.strip().lower() in (FAKE_NULLS | {""})
        else v
    )
    changed = _changed_count(before, after)
    df[col] = after
    return {"status": "applied", "cells_changed": changed, "warnings": []}


def _apply_standardize_case(df: pd.DataFrame, step: CleaningStep, _opts: dict) -> dict:
    col = step.column
    s = df[col]
    if pd.api.types.is_numeric_dtype(s.dtype):
        return {"status": "skipped", "cells_changed": 0, "warnings": ["Column is already numeric."]}
    mapping = _canonical_case_map(s)
    if not mapping:
        return {"status": "applied", "cells_changed": 0, "warnings": []}
    before = s.copy()
    after = s.map(lambda v: mapping.get(v, v) if isinstance(v, str) else v)
    changed = _changed_count(before, after)
    df[col] = after
    return {"status": "applied", "cells_changed": changed, "warnings": []}


def _apply_convert_to_numeric(df: pd.DataFrame, step: CleaningStep, opts: dict) -> dict:
    # ponytail: single-locale decimal parsing (US/Indian 1,500.00).
    # European decimals (1.500,00) trip the coercion-loss guard and roll back safely.
    col = step.column
    s = df[col]
    non_null = s.dropna()
    if non_null.empty:
        return {"status": "skipped", "cells_changed": 0, "warnings": ["No non-null values to convert."]}

    as_str = non_null.astype(str)
    found_symbols = sorted({sym for sym in _CURRENCY_SYMBOLS if as_str.str.contains(re.escape(sym), regex=True).any()})
    if len(found_symbols) > 1:
        return {
            "status": "rolled_back",
            "cells_changed": 0,
            "warnings": [f"Mixed currency symbols detected {found_symbols}; refused to strip."],
        }

    cleaned = s.map(
        lambda v: re.sub(_CURRENCY_NOISE_RE, "", str(v)) if pd.notna(v) else pd.NA
    )
    parsed = pd.to_numeric(cleaned, errors="coerce")
    new_na_mask = s.notna() & parsed.isna()
    loss_ratio = new_na_mask.sum() / len(non_null)
    if loss_ratio > opts["max_coercion_loss"]:
        examples = s[new_na_mask].unique()[:5].tolist()
        return {
            "status": "rolled_back",
            "cells_changed": 0,
            "warnings": [
                f"Coercion would nullify {int(new_na_mask.sum())}/{len(non_null)} values "
                f"({loss_ratio:.0%}); rolled back. Examples: {examples}"
            ],
        }

    step_warnings: list[str] = []
    if new_na_mask.any():
        examples = s[new_na_mask].unique()[:5].tolist()
        step_warnings.append(
            f"Coerced {int(new_na_mask.sum())} unparseable value(s) to NA: {examples}"
        )
        opts["coerced_to_na"] = True

    before = s.copy()
    valid_nums = parsed.dropna()
    if not valid_nums.empty and (valid_nums % 1 == 0).all():
        after = parsed.astype("Int64")
    else:
        after = parsed.astype("Float64")
    changed = _changed_count(before, after)
    df[col] = after
    return {"status": "applied", "cells_changed": changed, "warnings": step_warnings}


def _apply_parse_dates(df: pd.DataFrame, step: CleaningStep, opts: dict) -> dict:
    col = step.column
    s = df[col]
    non_null = s.dropna()
    if non_null.empty:
        return {"status": "skipped", "cells_changed": 0, "warnings": ["No non-null values to parse."]}

    normalized = s.map(
        lambda v: _SPACE_BEFORE_COMMA_RE.sub(",", str(v).strip()) if pd.notna(v) else pd.NA
    )
    dayfirst, warn = _infer_dayfirst(normalized, opts["dayfirst"])
    step_warnings = [warn] if warn else []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        # Parse ISO-8601 dates first so dayfirst=True never swaps YYYY-MM-DD to YYYY-DD-MM.
        iso_parsed = pd.to_datetime(normalized, format="ISO8601", errors="coerce")
        parsed = iso_parsed.copy()
        rem_mask = normalized.notna() & iso_parsed.isna()
        if rem_mask.any():
            parsed.loc[rem_mask] = pd.to_datetime(
                normalized.loc[rem_mask], format="mixed", dayfirst=dayfirst, errors="coerce"
            )

    new_na_mask = s.notna() & parsed.isna()
    loss_ratio = new_na_mask.sum() / len(non_null)
    if loss_ratio > opts["max_coercion_loss"]:
        examples = s[new_na_mask].unique()[:5].tolist()
        return {
            "status": "rolled_back",
            "cells_changed": 0,
            "warnings": step_warnings
            + [
                f"Date parsing would nullify {int(new_na_mask.sum())}/{len(non_null)} values "
                f"({loss_ratio:.0%}); rolled back. Examples: {examples}"
            ],
        }

    if new_na_mask.any():
        examples = s[new_na_mask].unique()[:5].tolist()
        step_warnings.append(
            f"Coerced {int(new_na_mask.sum())} unparseable date(s) to NA: {examples}"
        )
        opts["coerced_to_na"] = True

    before = s.copy()
    after = pd.Series(pd.NA, index=df.index, dtype="object")
    valid_mask = parsed.notna()
    after.loc[valid_mask] = parsed.loc[valid_mask].dt.strftime("%Y-%m-%d")
    changed = _changed_count(before, after)
    df[col] = after
    return {"status": "applied", "cells_changed": changed, "warnings": step_warnings}


def _apply_drop_duplicates(df: pd.DataFrame, step: CleaningStep, opts: dict) -> dict:
    if step.column != "ALL":
        return {
            "status": "skipped",
            "rows_changed": 0,
            "warnings": [
                f"Refused to deduplicate on single column '{step.column}'; requires column='ALL'."
            ],
        }
    step_warnings: list[str] = []
    if opts.get("coerced_to_na"):
        step_warnings.append(
            "An earlier conversion coerced unparseable value(s) to NA; pandas treats NA==NA during dedup."
        )
    before_rows = len(df)
    deduped = df.drop_duplicates(keep="first").reset_index(drop=True)
    dropped = before_rows - len(deduped)
    return {"status": "applied", "rows_changed": dropped, "warnings": step_warnings, "df": deduped}


def _apply_handle_missing(df: pd.DataFrame, step: CleaningStep, opts: dict) -> dict:
    col = step.column
    s = df[col]
    na_mask = s.isna()
    na_count = int(na_mask.sum())
    if na_count == 0:
        return {"status": "applied", "cells_changed": 0, "warnings": []}

    non_null = s.dropna()
    is_numeric = pd.api.types.is_numeric_dtype(s.dtype)
    if not is_numeric and not non_null.empty:
        is_numeric = bool(pd.to_numeric(non_null, errors="coerce").notna().all())

    if is_numeric:
        policy = opts["missing_numeric"]
        if policy == "median" and not non_null.empty:
            med = float(pd.to_numeric(non_null, errors="coerce").median())
            df[col] = s.fillna(med)
            return {
                "status": "applied",
                "cells_changed": na_count,
                "warnings": [f"Filled {na_count} missing numeric value(s) with median ({med})."],
            }
        return {
            "status": "applied",
            "cells_changed": 0,
            "warnings": [f"Left {na_count} missing numeric value(s) as NA (policy='leave')."],
        }

    policy = opts["missing_text"]
    if policy == "unknown":
        df[col] = s.fillna("Unknown")
        return {
            "status": "applied",
            "cells_changed": na_count,
            "warnings": [f"Filled {na_count} missing text value(s) with 'Unknown'."],
        }
    return {
        "status": "applied",
        "cells_changed": 0,
        "warnings": [f"Left {na_count} missing text value(s) as NA (policy='leave')."],
    }


def _apply_flag_outliers(df: pd.DataFrame, step: CleaningStep, _opts: dict) -> dict:
    col = step.column
    s = df[col]
    # Parse temporarily so numeric columns loaded as str (like quantity) still work.
    numeric = pd.to_numeric(s, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return {
            "status": "skipped",
            "cells_changed": 0,
            "warnings": [f"Column '{col}' has no numeric values for outlier detection."],
        }

    flagged = 0
    step_warnings: list[str] = []

    # Only flag negatives as anomalies when the column is mostly non-negative,
    # avoiding false alarms on columns like temperature or profit_loss.
    if (valid >= 0).mean() >= 0.9 and (valid < 0).any():
        flagged += _append_flag(df, numeric < 0, f"{col}:negative")
    elif (valid < 0).any():
        step_warnings.append(
            f"Column '{col}' has {int((valid < 0).sum())} negative values (>=10%); skipped negative flag."
        )

    bounds = iqr_bounds(valid)
    if bounds is not None:
        low, high = bounds
        flagged += _append_flag(df, numeric < low, f"{col}:iqr_low")
        flagged += _append_flag(df, numeric > high, f"{col}:iqr_high")

    return {"status": "applied", "cells_changed": flagged, "warnings": step_warnings}


def _apply_other(_df: pd.DataFrame, step: CleaningStep, _opts: dict) -> dict:
    return {
        "status": "skipped",
        "cells_changed": 0,
        "warnings": [f"Action 'other' requires manual review: {step.issue}"],
    }


HANDLERS = {
    "strip_whitespace": _apply_strip_whitespace,
    "replace_fake_nulls": _apply_replace_fake_nulls,
    "standardize_case": _apply_standardize_case,
    "convert_to_numeric": _apply_convert_to_numeric,
    "parse_dates": _apply_parse_dates,
    "drop_duplicates": _apply_drop_duplicates,
    "handle_missing": _apply_handle_missing,
    "flag_outliers": _apply_flag_outliers,
    "other": _apply_other,
}


def _atomic_write_csv(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=output_path.parent, suffix=".tmp")
    try:
        os.close(fd)
        df.to_csv(tmp_name, index=False, encoding="utf-8")
        os.replace(tmp_name, output_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _verify_outputs(
    before: dict,
    after: dict,
    execution_log: list[dict],
) -> tuple[list[dict], list[str]]:
    checks: list[dict] = []
    before_cols = set(before["column_info"].keys())
    after_cols = set(after["column_info"].keys())
    extra_cols = after_cols - before_cols
    missing_cols = before_cols - after_cols

    checks.append(
        {
            "check": "original_columns_preserved",
            "passed": not missing_cols and extra_cols <= {_FLAGS_COL},
            "detail": f"missing={sorted(missing_cols)}, added={sorted(extra_cols)}",
        }
    )

    for entry in execution_log:
        if entry["status"] != "applied":
            continue
        col, action = entry["column"], entry["action"]
        if action == "drop_empty_rows":
            empty_after = after["file_info"].get("empty_rows", 0)
            checks.append(
                {
                    "check": "ALL:no_empty_rows",
                    "passed": empty_after == 0,
                    "detail": f"empty_rows after={empty_after}",
                }
            )
        elif action == "drop_duplicates":
            dup_after = after["file_info"]["duplicate_rows"]
            checks.append(
                {
                    "check": "ALL:duplicate_rows_zero",
                    "passed": dup_after == 0,
                    "detail": f"duplicate_rows after={dup_after}",
                }
            )
        elif col in after["column_info"]:
            stats = after["column_info"][col]
            if action == "strip_whitespace":
                ok = not stats.get("has_whitespace_issues", False)
                checks.append(
                    {"check": f"{col}:no_whitespace_issues", "passed": ok, "detail": str(ok)}
                )
            elif action == "replace_fake_nulls":
                fn = stats.get("fake_null_count", 0)
                checks.append(
                    {"check": f"{col}:no_fake_nulls", "passed": fn == 0, "detail": f"fake_nulls={fn}"}
                )
            elif action == "parse_dates":
                ok = not stats.get("has_mixed_date_formats", False)
                checks.append(
                    {"check": f"{col}:consistent_date_formats", "passed": ok, "detail": str(ok)}
                )
            elif action == "convert_to_numeric":
                ok = not stats.get("looks_numeric_text", False)
                checks.append(
                    {"check": f"{col}:converted_from_text", "passed": ok, "detail": str(ok)}
                )

    unaddressed: list[str] = []
    if after["file_info"].get("empty_rows", 0) > 0:
        unaddressed.append(f"ALL: {after['file_info']['empty_rows']} empty row(s) remain")
    if after["file_info"]["duplicate_rows"] > 0:
        unaddressed.append(f"ALL: {after['file_info']['duplicate_rows']} duplicate row(s) remain")
    for col, stats in after["column_info"].items():
        if col == _FLAGS_COL:
            continue
        if stats.get("fake_null_count", 0) > 0:
            unaddressed.append(
                f"{col}: {stats['fake_null_count']} fake null(s) remain ({stats.get('fake_null_examples', [])})"
            )
        if stats.get("null_count", 0) > 0:
            unaddressed.append(f"{col}: {stats['null_count']} missing value(s) remain")
        if stats.get("has_whitespace_issues"):
            unaddressed.append(f"{col}: leading/trailing whitespace remains")
        if stats.get("has_mixed_case"):
            unaddressed.append(f"{col}: mixed case remains ({stats.get('mixed_case_examples', [])})")
        if stats.get("looks_numeric_text"):
            unaddressed.append(f"{col}: numeric values still stored as text")
        if stats.get("has_mixed_date_formats"):
            unaddressed.append(f"{col}: mixed date formats remain")
        if stats.get("negative_count", 0) > 0:
            unaddressed.append(f"{col}: {stats['negative_count']} negative value(s)")
        if stats.get("outlier_examples"):
            unaddressed.append(f"{col}: outlier values present ({stats['outlier_examples']})")

    return checks, unaddressed


def execute_cleaning_plan(
    input_path: str | Path,
    output_path: str | Path,
    plan: CleaningPlan,
    *,
    dayfirst: bool = True,
    missing_text: Literal["leave", "unknown"] = "leave",
    missing_numeric: Literal["leave", "median"] = "leave",
    max_coercion_loss: float = 0.1,
    auto_augment: bool = False,
) -> dict:
    # ponytail: in-memory pandas execution fits CSVs up to ~hundreds of MB;
    # swap to DuckDB for larger-than-RAM datasets.
    in_path = Path(input_path)
    out_path = Path(output_path)
    if out_path.resolve() == in_path.resolve():
        raise ValueError(f"Refusing to overwrite input file: {in_path}")

    df = read_raw_csv(in_path)
    validate_plan_columns(plan, set(df.columns))
    before_profile = profiler_csv(in_path)

    # Convert exact empty CSV cells to pd.NA immediately so handle_missing detects
    # real blanks even when no replace_fake_nulls step exists for the column.
    df = df.map(lambda v: pd.NA if v == "" else v)

    execution_log: list[dict] = []
    if len(df) > 0 and len(df.columns) > 0:
        all_blank = df.map(lambda v: pd.isna(v) or (isinstance(v, str) and v.strip() == "")).all(axis=1)
        if all_blank.any():
            dropped_blank = int(all_blank.sum())
            df = df.loc[~all_blank].reset_index(drop=True)
            execution_log.append(
                {
                    "column": "ALL",
                    "action": "drop_empty_rows",
                    "issue": f"{dropped_blank} completely blank row(s)",
                    "details": "Dropped rows where every cell was empty or whitespace",
                    "source": "builtin",
                    "status": "applied",
                    "rows_changed": dropped_blank,
                    "warnings": [],
                }
            )

    tagged_steps: list[tuple[CleaningStep, str]] = [(s, "plan") for s in plan.steps]
    if auto_augment:
        for gap_step in build_deterministic_gap_steps(before_profile, plan.steps):
            tagged_steps.append((gap_step, "auto_augment"))

    ordered_steps = sorted(
        tagged_steps,
        key=lambda item: ACTION_PRIORITY.get(item[0].action, 99),
    )

    opts = {
        "dayfirst": dayfirst,
        "missing_text": missing_text,
        "missing_numeric": missing_numeric,
        "max_coercion_loss": max_coercion_loss,
        "coerced_to_na": False,
    }

    for step, source in ordered_steps:
        snapshot = df.copy()
        try:
            result = HANDLERS[step.action](df, step, opts)
            new_df = result.pop("df", None)
            if result["status"] == "rolled_back":
                df = snapshot
            elif new_df is not None:
                df = new_df
        except Exception as exc:
            df = snapshot
            result = {
                "status": "rolled_back",
                "cells_changed": 0,
                "warnings": [f"{type(exc).__name__}: {exc}"],
            }

        execution_log.append(
            {
                "column": step.column,
                "action": step.action,
                "issue": step.issue,
                "details": step.details,
                "source": source,
                **result,
            }
        )

    _atomic_write_csv(df, out_path)

    after_profile = profiler_csv(out_path)
    checks, unaddressed = _verify_outputs(before_profile, after_profile, execution_log)

    return {
        "input_path": str(in_path),
        "output_path": str(out_path),
        "rows_before": before_profile["file_info"]["rows"],
        "rows_after": after_profile["file_info"]["rows"],
        "rows_dropped": before_profile["file_info"]["rows"] - after_profile["file_info"]["rows"],
        "flagged_rows": int(df[_FLAGS_COL].notna().sum()) if _FLAGS_COL in df.columns else 0,
        "execution_log": execution_log,
        "before_summary": {
            "file_info": before_profile["file_info"],
            "column_info": before_profile["column_info"],
        },
        "after_summary": {
            "file_info": after_profile["file_info"],
            "column_info": after_profile["column_info"],
        },
        "verification_checks": checks,
        "unaddressed_issues": unaddressed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute a validated CleaningPlan deterministically.")
    parser.add_argument("input_csv", help="Path to raw input CSV")
    parser.add_argument("--output", help="Path to cleaned output CSV")
    parser.add_argument("--plan", help="Path to saved CleaningPlan JSON (runs Ollama planner if omitted)")
    parser.add_argument("--report", help="Optional path to save JSON audit report")
    parser.add_argument(
        "--monthfirst",
        action="store_true",
        help="Default to MM/DD/YYYY when numeric dates are completely ambiguous",
    )
    parser.add_argument("--missing-text", choices=["leave", "unknown"], default="leave")
    parser.add_argument("--missing-numeric", choices=["leave", "median"], default="leave")
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Run only LLM-generated steps without filling missed deterministic profiler steps",
    )
    args = parser.parse_args()

    in_path = Path(args.input_csv)
    out_path = Path(args.output) if args.output else in_path.with_name(f"cleaned_{in_path.name}")

    if args.plan:
        plan = CleaningPlan.model_validate_json(Path(args.plan).read_text(encoding="utf-8"))
    else:
        from .planner import create_cleaning_plan

        plan, _ = create_cleaning_plan(profiler_csv(in_path))

    report = execute_cleaning_plan(
        in_path,
        out_path,
        plan,
        dayfirst=not args.monthfirst,
        missing_text=args.missing_text,
        missing_numeric=args.missing_numeric,
        auto_augment=not args.no_augment,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.report:
        Path(args.report).write_text(text, encoding="utf-8")
        print(f"Cleaned CSV -> {out_path}")
        print(f"Audit report -> {args.report}")
    else:
        print(text)


if __name__ == "__main__":
    main()
