import copy
import json
from typing import Literal
from ollama import chat
from pydantic import BaseModel, Field
from .profiler import compute_token_budget, profiler_csv

_ISSUE_FLAG_KEYS = (
    "null_count",
    "fake_null_count",
    "has_whitespace_issues",
    "has_mixed_case",
    "looks_numeric_text",
    "has_mixed_date_formats",
    "negative_count",
    "outlier_examples",
)


class CleaningStep(BaseModel):
    column: str = Field(description="Exact column name, or 'ALL' for table-wide fixes like duplicates")
    issue: str = Field(description="Brief description of the detected data bug")
    action: Literal[
        "drop_duplicates",
        "strip_whitespace",
        "standardize_case",
        "convert_to_numeric",
        "parse_dates",
        "replace_fake_nulls",
        "handle_missing",
        "flag_outliers",
        "other",
    ]
    details: str = Field(description="Exact steps to fix this issue safely")


class CleaningPlan(BaseModel):
    dataset_summary: str = Field(description="One-sentence overview of overall dataset health")
    steps: list[CleaningStep] = Field(description="Ordered list of cleaning steps needed for the dataset")


def build_plan_schema(columns: list[str]) -> dict:
    schema = copy.deepcopy(CleaningPlan.model_json_schema())
    step_props = schema["$defs"]["CleaningStep"]["properties"]
    step_props["column"]["enum"] = ["ALL", *columns]
    return schema


def validate_plan_columns(plan: CleaningPlan, valid_columns: set[str]) -> CleaningPlan:
    allowed = valid_columns | {"ALL"}
    invalid = [step.column for step in plan.steps if step.column not in allowed]
    if invalid:
        raise ValueError(f"CleaningPlan references unknown column(s): {invalid}")
    return plan


def _compact_profile_json(profile: dict) -> str:
    payload = dict(profile)
    if len(profile.get("column_info", {})) > 10 and "sample_rows" in payload:
        payload["sample_rows"] = payload["sample_rows"][:2]
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def build_deterministic_gap_steps(
    profile: dict,
    existing_steps: list[CleaningStep],
) -> list[CleaningStep]:
    """Fill safe mechanical steps the LLM missed (never auto-adds convert_to_numeric)."""
    existing = {(s.column, s.action) for s in existing_steps}
    added: list[CleaningStep] = []

    def _add(column: str, action: str, issue: str) -> None:
        if (column, action) not in existing:
            existing.add((column, action))
            added.append(
                CleaningStep(column=column, issue=issue, action=action, details="auto-added from profiler")
            )

    if profile.get("file_info", {}).get("duplicate_rows", 0) > 0:
        _add("ALL", "drop_duplicates", "Duplicate rows detected by profiler")

    for col, stats in profile.get("column_info", {}).items():
        if stats.get("has_whitespace_issues"):
            _add(col, "strip_whitespace", "Leading/trailing whitespace detected by profiler")
        if stats.get("fake_null_count", 0) > 0:
            _add(col, "replace_fake_nulls", "Placeholder/fake null values detected by profiler")
        if stats.get("has_mixed_case"):
            _add(col, "standardize_case", "Inconsistent capitalisation detected by profiler")
        if stats.get("has_mixed_date_formats"):
            _add(col, "parse_dates", "Mixed date formats detected by profiler")
        is_numeric = stats.get("dtype") in {"int64", "float64"} or (col, "convert_to_numeric") in existing
        if is_numeric and (stats.get("negative_count", 0) > 0 or stats.get("outlier_examples")):
            _add(col, "flag_outliers", "Negative or extreme outlier values detected by profiler")

    return added


def _estimate_plan_predict(profile: dict) -> int:
    issue_count = 1 if profile.get("file_info", {}).get("duplicate_rows", 0) > 0 else 0
    for col_stats in profile.get("column_info", {}).values():
        issue_count += sum(1 for key in _ISSUE_FLAG_KEYS if col_stats.get(key))
    return max(1024, min(4096, issue_count * 70 + 256))


def create_cleaning_plan(
    profile: dict,
    model_name: str = "qwen3:4b",
    think: bool | None = False,
):
    columns = list(profile["column_info"].keys())
    profile_text = _compact_profile_json(profile)
    schema = build_plan_schema(columns)
    system_prompt = """You are a strict data-cleaning planner.
Audit the entire dataset profile JSON—including file_info, every column in column_info, and sample_rows—and report ALL real data quality issues supported by the report.
Pay attention to deterministic flags such as fake_null_count, fake_null_examples, has_whitespace_issues, has_mixed_case, looks_numeric_text, has_mixed_date_formats, negative_count, and outlier_examples.

Systematically check for:
1. Table-level duplicates: If duplicate_rows > 0, add a 'drop_duplicates' step with column='ALL'.
2. Missing and placeholder values: Flag placeholder/fake nulls (fake_null_count > 0) with 'replace_fake_nulls' and standard missing values (null_count > 0) with 'handle_missing'.
3. Type mismatches: Check dtype, looks_numeric_text, has_mixed_date_formats, and sample_rows for numeric columns stored as text using 'convert_to_numeric', and date/time columns with mixed formats using 'parse_dates'.
4. Text hygiene: Flag leading/trailing whitespace with 'strip_whitespace' and inconsistent capitalisation with 'standardize_case' as separate steps when both appear.
5. Numeric anomalies: Check numeric stats, negative_count, outlier_examples, and sample_rows for impossible values or extreme outliers using 'flag_outliers'.

Rules:
- Every single issue mentioned in dataset_summary MUST have a corresponding entry in steps.
- A column with multiple issues MUST have multiple separate steps (do not limit to one step per column).
- NEVER include a step for a clean column or a column with no issues—omit clean columns from steps completely.
- Only report issues clearly backed by the JSON; do not touch clean columns or valid ID columns.
- Write clear, concise plain-English descriptions in 'issue' and keep 'details' short (one brief phrase).
- Return valid JSON matching the required schema."""

    user_prompt = f"Inspect the full profile JSON below and list every cleaning step needed:\n{profile_text}"
    schema_chars = len(json.dumps(schema, separators=(",", ":"), ensure_ascii=False))
    num_ctx, num_predict = compute_token_budget(
        len(system_prompt) + len(user_prompt) + schema_chars,
        num_predict=_estimate_plan_predict(profile),
    )

    extra = {"think": think} if think is not None else {}

    response = chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        format=schema,
        options={
            "temperature": 0,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "repeat_penalty": 1.1,
        },
        **extra,
    )

    content = response.message.content
    if getattr(response, "done_reason", None) == "length":
        raise RuntimeError(
            f"Planner output was truncated (hit num_predict={num_predict}, num_ctx={num_ctx}). "
            "Try a smaller CSV or batch columns."
        )

    plan = CleaningPlan.model_validate_json(content)
    validate_plan_columns(plan, set(columns))
    return plan, response


if __name__ == "__main__":
    report = profiler_csv("data/messy_data.csv")
    plan, _ = create_cleaning_plan(report)
    print(plan.model_dump_json(indent=2))
