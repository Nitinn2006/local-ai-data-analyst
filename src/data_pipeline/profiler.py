from pathlib import Path
import json
import math
import re
import warnings
import pandas as pd

FAKE_NULLS = {"n/a", "na", "null", "none", "-", "nan"}
_CURRENCY_NOISE_RE = r"(?i)[₹$€£,\s]|\b(?:rs|inr|usd|eur|gbp)\b\.?"


def compute_token_budget(
    prompt_chars: int,
    *,
    num_predict: int,
    min_ctx: int = 4096,
    max_ctx: int = 16384,
) -> tuple[int, int]:
    # ponytail: chars/3 heuristic for JSON+schema prompts; switch to a real tokenizer
    # or column batching if CSVs exceed max_ctx.
    est_input = math.ceil(prompt_chars / 3) + 256
    needed = est_input + num_predict
    if needed > max_ctx:
        raise ValueError(
            f"Prompt + output estimate (~{needed} tokens) exceeds max_ctx={max_ctx}. "
            "Dataset has too many columns/issues for a single LLM call."
        )
    for bucket in (4096, 8192, 16384):
        if min_ctx <= bucket <= max_ctx and needed <= bucket:
            return bucket, num_predict
    return max_ctx, num_predict


_RAW_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


def read_raw_csv(file_path: str | Path) -> pd.DataFrame:
    # Read as raw strings without default NA coercion so fake nulls like "N/A"
    # stay distinct from truly empty cells. utf-8-sig strips Excel BOM headers.
    last_err: Exception | None = None
    for enc in _RAW_ENCODINGS:
        try:
            return pd.read_csv(file_path, dtype=str, keep_default_na=False, encoding=enc)
        except UnicodeDecodeError as exc:
            last_err = exc
    raise RuntimeError(f"Failed to decode CSV with encodings {_RAW_ENCODINGS}: {last_err}") from last_err


def iqr_bounds(values: pd.Series) -> tuple[float, float] | None:
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    if pd.isna(iqr) or iqr <= 0:
        return None
    return float(q1 - 3 * iqr), float(q3 + 3 * iqr)


def _iqr_outlier_examples(values: pd.Series, limit: int = 5) -> list[float]:
    bounds = iqr_bounds(values)
    if bounds is None:
        return []
    low, high = bounds
    outliers = values[(values < low) | (values > high)]
    return [float(v) for v in outliers.unique()[:limit]]


def _mixed_case_examples(values: pd.Series, limit: int = 5) -> list[str]:
    stripped = values.str.strip()
    grouped = stripped.groupby(stripped.str.lower()).unique()
    examples: list[str] = []
    for variants in grouped:
        if len(variants) > 1:
            examples.extend(variants.tolist())
        if len(examples) >= limit:
            break
    return examples[:limit]


def _date_pattern(value: str) -> str:
    return re.sub(r"\d", "D", re.sub(r"[A-Za-z]+", "MMM", value.strip()))


def profiler_csv(file_path: str | Path) -> dict:
    df = read_raw_csv(file_path)
    cols_with_ws = [c for c in df.columns if c != c.strip()]

    empty_row_count = (
        int(
            pd.DataFrame({c: df[c].str.strip() == "" for c in df.columns})
            .all(axis=1)
            .sum()
        )
        if len(df) > 0 and len(df.columns) > 0
        else 0
    )

    file_info: dict = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    if empty_row_count > 0:
        file_info["empty_rows"] = empty_row_count
    if cols_with_ws:
        file_info["columns_with_whitespace"] = cols_with_ws

    columns_info: dict = {}
    for col in df.columns:
        raw = df[col]
        empty_mask = raw == ""
        non_empty = raw[~empty_mask]
        fake_mask = non_empty.str.strip().str.lower().isin(FAKE_NULLS | {""})
        valid = non_empty[~fake_mask]

        null_count = int(empty_mask.sum())
        null_pct = round((null_count / len(df)) * 100, 2) if len(df) > 0 else 0.0
        fake_null_count = int(fake_mask.sum())

        col_stats: dict = {
            "dtype": "str",
            "null_count": null_count,
            "null_pct": null_pct,
            "fake_null_count": fake_null_count,
            "unique_count": int(valid.nunique()),
        }
        if fake_null_count > 0:
            col_stats["fake_null_examples"] = non_empty[fake_mask].unique()[:5].tolist()

        if valid.empty:
            columns_info[col] = col_stats
            continue

        parsed_num = pd.to_numeric(valid, errors="coerce")
        if parsed_num.notna().all():
            col_stats["dtype"] = "int64" if (parsed_num % 1 == 0).all() else "float64"
            col_stats["min"] = float(parsed_num.min())
            col_stats["max"] = float(parsed_num.max())
            col_stats["median"] = float(parsed_num.median())
            neg_count = int((parsed_num < 0).sum())
            if neg_count > 0:
                col_stats["negative_count"] = neg_count
            outliers = _iqr_outlier_examples(parsed_num)
            if outliers:
                col_stats["outlier_examples"] = outliers
        else:
            col_stats["sample_values"] = valid.unique()[:5].tolist()
            ws_mask = valid != valid.str.strip()
            col_stats["has_whitespace_issues"] = bool(ws_mask.any())
            if col_stats["has_whitespace_issues"]:
                col_stats["whitespace_examples"] = valid[ws_mask].unique()[:5].tolist()

            mixed_case = _mixed_case_examples(valid)
            col_stats["has_mixed_case"] = bool(mixed_case)
            if mixed_case:
                col_stats["mixed_case_examples"] = mixed_case

            stripped_num = pd.to_numeric(
                valid.str.replace(_CURRENCY_NOISE_RE, "", regex=True), errors="coerce"
            )
            if stripped_num.notna().mean() >= 0.8:
                col_stats["looks_numeric_text"] = True
                non_plain = valid[parsed_num.isna() & stripped_num.notna()]
                if not non_plain.empty:
                    col_stats["numeric_text_examples"] = non_plain.unique()[:5].tolist()
                outliers = _iqr_outlier_examples(stripped_num.dropna())
                if outliers:
                    col_stats["outlier_examples"] = outliers
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    parsed_dates = pd.to_datetime(
                        valid, format="mixed", dayfirst=True, errors="coerce"
                    )
                if parsed_dates.notna().mean() >= 0.8:
                    patterns: dict[str, str] = {}
                    for v in valid[parsed_dates.notna()].unique():
                        patterns.setdefault(_date_pattern(v), v)
                    if len(patterns) > 1:
                        col_stats["has_mixed_date_formats"] = True
                        col_stats["date_format_examples"] = list(patterns.values())[:5]

        columns_info[col] = col_stats

    sample_rows = [
        {k: (None if v == "" else v) for k, v in row.items()}
        for row in df.head(5).to_dict(orient="records")
    ]

    return {
        "file_info": file_info,
        "column_info": columns_info,
        "sample_rows": sample_rows,
    }


if __name__ == "__main__":
    report = profiler_csv("data/messy_data.csv")
    print(json.dumps(report, indent=2, ensure_ascii=False))
