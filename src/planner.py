import json
from pydantic import BaseModel, Field
from ollama import chat
from profiler import profiler_csv
from typing import Literal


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
        "other"
    ]
    details: str = Field(description="Exact steps to fix this issue safely")


class CleaningPlan(BaseModel):
    dataset_summary: str = Field(description="One-sentence overview of overall dataset health")
    steps: list[CleaningStep] = Field(description="Ordered list of cleaning steps needed for the dataset")


def create_cleaning_plan(profile: dict, model_name: str = "qwen2.5-coder:3b"):
    profile_text = json.dumps(profile, indent=2, ensure_ascii=False)
    system_prompt = """You are a strict data-cleaning planner.
    Audit the entire dataset profile JSON—including file_info, every column in column_info, and sample_rows—and report ALL real data quality issues supported by the report.

    Systematically check for:
    1. Table-level duplicates: If duplicate_rows > 0, add a 'drop_duplicates' step with column='ALL'.
    2. Missing and placeholder values: Flag placeholder/fake nulls with 'replace_fake_nulls' and standard missing values (null_count > 0) with 'handle_missing'.
    3. Type mismatches: Check dtype and sample_rows for numeric columns stored as text (due to symbols, separators, or units) using 'convert_to_numeric', and date/time columns with mixed formats using 'parse_dates'.
    4. Text hygiene: Flag leading/trailing whitespace with 'strip_whitespace' and inconsistent capitalisation with 'standardize_case' as separate steps when both appear.
    5. Numeric anomalies: Check numeric stats and sample_rows for impossible values or extreme outliers using 'flag_outliers'.

    Rules:
    - Only report issues clearly backed by the JSON; do not touch clean columns or valid ID columns.
    - Write clear plain-English descriptions in 'issue' instead of copying raw JSON key names.
    - Return valid JSON matching the required schema.
    - Every single issue mentioned in dataset_summary MUST have a corresponding entry in steps.
    - A column with multiple issues MUST have multiple separate steps (do not limit to one step per column).
    - NEVER include a step for a clean column or a column with no issues—omit clean columns from steps completely.
    - Only report issues clearly backed by the JSON; do not touch clean columns or valid ID columns.
    - Write clear plain-English descriptions in 'issue' instead of copying raw JSON key names.
    - Return valid JSON matching the required schema."""

    response = chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",
             "content": f"Inspect the full profile JSON below and list every cleaning step needed:\n{profile_text}"},
        ],
        format=CleaningPlan.model_json_schema(),
        options={"temperature": 0, "num_ctx": 4096,"num_predict":1024,"repeat_penalty":1.1},
    )

    plan = CleaningPlan.model_validate_json(response.message.content)
    return plan, response


if __name__ == '__main__':
    report = profiler_csv("data/messy_data.csv")
    plan,response = create_cleaning_plan(report)
    print(plan.model_dump_json(indent=2))
