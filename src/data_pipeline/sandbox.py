"""Isolated DuckDB read-only SQL runner using a subprocess, timeout, and engine lock-down.

Note: This defends against accidental bad SQL, runaway queries, and DuckDB
file/network escapes inside the engine. It is not a kernel container (use
Docker/gVisor for hostile multi-tenant workloads).
"""

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

# Strip comments and quoted literals/identifiers (handling '' and "" escapes)
# before checking semicolons or keyword boundaries so columns like created_at,
# is_deleted, or literals like 'Deleted' never trigger false blocks.
_SQL_STRIP_RE = re.compile(
    r"--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"",
)

_BLOCKED_KEYWORDS_RE = re.compile(
    r"\b("
    r"COPY|ATTACH|DETACH|CONNECT|EXPORT|IMPORT|PRAGMA|CALL|INSTALL|LOAD|"
    r"CREATE|DROP|ALTER|INSERT|UPDATE|DELETE|TRUNCATE|MERGE|REPLACE|"
    r"GRANT|REVOKE|SET|RESET|VACUUM|CHECKPOINT"
    r")\b",
    re.IGNORECASE,
)

_ALLOWED_START_RE = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)

_ENCODINGS = ("utf-8", "cp1252", "latin-1")


class SQLValidationError(ValueError):
    """Raised when a SQL statement fails read-only safety validation."""


def validate_sql(sql: str) -> str:
    if not isinstance(sql, str) or not sql.strip():
        raise SQLValidationError("SQL query is empty.")
    if "$$" in sql:
        raise SQLValidationError("Dollar-quoted SQL strings ('$$') are not allowed.")

    cleaned = sql.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise SQLValidationError("SQL query is empty.")

    stripped = _SQL_STRIP_RE.sub(" ", cleaned)
    if ";" in stripped:
        raise SQLValidationError("Multiple SQL statements are not allowed.")
    if not _ALLOWED_START_RE.match(stripped):
        raise SQLValidationError("Only read-only SELECT / WITH queries are allowed.")

    match = _BLOCKED_KEYWORDS_RE.search(stripped)
    if match:
        raise SQLValidationError(f"Blocked SQL keyword: {match.group(1).upper()}")

    return cleaned


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, Decimal):
        fval = float(value)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (int, str)):
        return value
    return str(value)


def _load_csv_into_duckdb(con: duckdb.DuckDBPyConnection, csv_path: Path) -> None:
    last_err: Exception | None = None
    for enc in _ENCODINGS:
        try:
            con.execute(
                "CREATE OR REPLACE TABLE data AS SELECT * FROM read_csv_auto(?, encoding=?)",
                [str(csv_path), enc],
            )
            return
        except duckdb.Error as exc:
            last_err = exc
    raise RuntimeError(f"Failed to load CSV with encodings {_ENCODINGS}: {last_err}") from last_err


def _lock_duckdb(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("SET memory_limit = '1GB'")
    con.execute("SET autoinstall_known_extensions = false")
    con.execute("SET autoload_known_extensions = false")
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")


def describe_csv(
    csv_path: str | Path,
    *,
    sample_rows: int = 3,
    max_cell_len: int = 80,
) -> dict:
    path = Path(csv_path).resolve()
    con = duckdb.connect(":memory:")
    try:
        _load_csv_into_duckdb(con, path)
        desc = con.execute("DESCRIBE data").fetchall()
        columns = [{"name": row[0], "type": row[1]} for row in desc]
        row_count = int(con.execute("SELECT COUNT(*) FROM data").fetchone()[0])
        col_names = [c["name"] for c in columns]
        raw_samples = con.execute("SELECT * FROM data LIMIT ?", [sample_rows]).fetchall()
        samples = []
        for row in raw_samples:
            safe_row = {}
            for name, val in zip(col_names, row):
                sval = _json_safe(val)
                if isinstance(sval, str) and len(sval) > max_cell_len:
                    sval = sval[: max_cell_len - 3] + "..."
                safe_row[name] = sval
            samples.append(safe_row)
        return {"row_count": row_count, "columns": columns, "sample_rows": samples}
    finally:
        con.close()


def _run_sql_in_process(csv_path: Path, sql: str, max_rows: int) -> dict:
    con = duckdb.connect(":memory:")
    try:
        _load_csv_into_duckdb(con, csv_path)
        _lock_duckdb(con)
        cursor = con.execute(sql)
        if cursor.description is None:
            return {"ok": False, "error": "Query returned no result set.", "error_type": "sql_error"}
        columns = [col[0] for col in cursor.description]
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = [[_json_safe(v) for v in row] for row in fetched[:max_rows]]
        return {
            "ok": True,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
        }
    except duckdb.Error as exc:
        return {"ok": False, "error": str(exc), "error_type": "sql_error"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "error_type": "sql_error"}
    finally:
        con.close()


def run_sql(
    csv_path: str | Path,
    sql: str,
    *,
    timeout_s: float = 10.0,
    max_rows: int = 500,
) -> dict:
    # ponytail: re-loads the CSV into an in-memory DuckDB table per subprocess call;
    # fine up to tens of MB. Cache a session .parquet/.duckdb file for larger files.
    try:
        safe_sql = validate_sql(sql)
    except SQLValidationError as exc:
        return {"ok": False, "error": str(exc), "error_type": "blocked"}

    path = Path(csv_path).resolve()
    if not path.is_file():
        return {"ok": False, "error": f"CSV file not found: {path}", "error_type": "sql_error"}

    payload = json.dumps({"csv_path": str(path), "sql": safe_sql, "max_rows": max_rows})
    # Inherit default env on Windows so Python/DuckDB C++ DLLs always resolve cleanly.
    env = os.environ.copy()

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "data_pipeline.sandbox", "--worker"],
                input=payload,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout_s,
                cwd=tmpdir,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "error": f"Query timed out after {timeout_s}s.",
                "error_type": "timeout",
            }

    if not proc.stdout.strip():
        err = proc.stderr.strip() or f"Worker exited with code {proc.returncode}."
        return {"ok": False, "error": err, "error_type": "sql_error"}

    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "error": f"Invalid worker JSON output: {exc}",
            "error_type": "sql_error",
        }


def _worker_main() -> None:
    try:
        payload = json.loads(sys.stdin.read())
        result = _run_sql_in_process(
            Path(payload["csv_path"]),
            payload["sql"],
            int(payload["max_rows"]),
        )
    except Exception as exc:
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "error_type": "sql_error"}
    sys.stdout.write(json.dumps(result, allow_nan=False, ensure_ascii=False))


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker_main()
