"""Thin Streamlit UI for the local CSV cleaning & DuckDB analytics pipeline."""

import hashlib
import json
import re
import tempfile
from pathlib import Path

import ollama
import pandas as pd
import streamlit as st

from data_pipeline.analyst import ask_dataset
from data_pipeline.executor import execute_cleaning_plan
from data_pipeline.planner import CleaningPlan, create_cleaning_plan
from data_pipeline.profiler import profiler_csv

DEMO_CSV = Path(__file__).resolve().parent / "data" / "messy_data.csv"
PLANNER_MODEL = "qwen3:4b"
ANALYST_MODEL = "qwen2.5-coder:3b"


def _init_state() -> None:
    defaults = {
        "session_dir": tempfile.mkdtemp(prefix="data_pipeline_"),
        "last_upload_fp": None,
        "active_source": None,
        "dataset_name": None,
        "raw_csv": None,
        "profile": None,
        "plan": None,
        "plan_version": 0,
        "cleaned_csv": None,
        "report": None,
        "qa_history": [],
        "qa_next_id": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name) or "uploaded.csv"


def _load_dataset(name: str, raw_path: Path, source: str) -> None:
    profile = profiler_csv(raw_path)
    st.session_state["active_source"] = source
    st.session_state["dataset_name"] = name
    st.session_state["raw_csv"] = str(raw_path)
    st.session_state["profile"] = profile
    st.session_state["plan"] = None
    st.session_state["plan_version"] += 1
    st.session_state["cleaned_csv"] = None
    st.session_state["report"] = None
    st.session_state["qa_history"] = []


def _ensure_model_slot(target_model: str) -> None:
    """Unload any other model currently resident in VRAM via ollama.ps()."""
    running = ollama.ps().models
    for item in running:
        name = getattr(item, "model", None) or getattr(item, "name", None)
        if name and name != target_model:
            try:
                ollama.generate(model=name, prompt="", keep_alive=0)
            except Exception:
                pass


def _show_ollama_error(exc: Exception, model_name: str) -> None:
    if isinstance(exc, ollama.ResponseError):
        msg = str(getattr(exc, "error", exc))
        if getattr(exc, "status_code", None) == 404 or "not found" in msg.lower():
            st.error(f"Model `{model_name}` is not installed. Run: `ollama pull {model_name}`")
        else:
            st.error(f"Ollama error ({exc.status_code}): {msg}")
    elif isinstance(exc, (ConnectionError, OSError)) or type(exc).__name__ == "ConnectError":
        st.error("Ollama is not running — open the Ollama app or run `ollama serve`.")
    else:
        st.error(f"Unexpected error: {exc}")


def _column_summary_rows(profile: dict) -> list[dict]:
    rows = []
    for col, stats in profile["column_info"].items():
        flags = []
        if stats.get("has_whitespace_issues"):
            flags.append("whitespace")
        if stats.get("has_mixed_case"):
            flags.append("mixed_case")
        if stats.get("looks_numeric_text"):
            flags.append("numeric_text")
        if stats.get("has_mixed_date_formats"):
            flags.append("mixed_dates")
        if stats.get("negative_count", 0) > 0:
            flags.append(f"negatives({stats['negative_count']})")
        if stats.get("outlier_examples"):
            flags.append("outliers")
        rows.append(
            {
                "Column": col,
                "Type": stats["dtype"],
                "Nulls": stats["null_count"],
                "Fake Nulls": stats.get("fake_null_count", 0),
                "Unique": stats["unique_count"],
                "Flags": ", ".join(flags) or "clean",
            }
        )
    return rows


def main() -> None:
    st.set_page_config(page_title="Local Data Pipeline", layout="wide")
    _init_state()

    st.title("Local Data Pipeline")
    st.caption("Deterministic CSV profiling, local LLM cleaning plans, and sandboxed DuckDB analytics.")

    with st.sidebar:
        st.header("Dataset")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        demo_clicked = st.button("Load demo (messy_data.csv)", width="stretch")

        upload_bytes = uploaded.getvalue() if uploaded is not None else None
        upload_fp = hashlib.sha256(upload_bytes).hexdigest() if upload_bytes is not None else None
        if uploaded is None:
            st.session_state["last_upload_fp"] = None

        if demo_clicked:
            if DEMO_CSV.is_file():
                try:
                    _load_dataset(DEMO_CSV.name, DEMO_CSV, "demo")
                    # Record current uploader fingerprint so reruns stay on demo until a new file is uploaded.
                    st.session_state["last_upload_fp"] = upload_fp
                except Exception as exc:
                    st.error(f"Could not load demo CSV: {exc}")
            else:
                st.error(f"Demo file not found: {DEMO_CSV}")
        elif uploaded is not None and upload_fp != st.session_state["last_upload_fp"]:
            raw_path = Path(st.session_state["session_dir"]) / f"{upload_fp[:8]}_{_safe_filename(uploaded.name)}"
            raw_path.write_bytes(upload_bytes)
            try:
                _load_dataset(uploaded.name, raw_path, "upload")
                st.session_state["last_upload_fp"] = upload_fp
            except Exception as exc:
                st.session_state["last_upload_fp"] = upload_fp
                st.error(f"Could not read CSV: {exc}")

        st.divider()
        st.header("Cleaning Policy")
        date_order = st.radio(
            "How to read ambiguous input dates",
            options=["DD/MM/YYYY", "MM/DD/YYYY"],
            index=0,
            help=(
                "Only affects how ambiguous input dates like 07/01/2026 are read "
                "(7 Jan vs Jan 7). Output dates are always saved as ISO YYYY-MM-DD."
            ),
        )
        st.caption("Output dates are always saved as ISO `YYYY-MM-DD`.")
        dayfirst = date_order == "DD/MM/YYYY"
        missing_text = st.selectbox("Missing text values", options=["leave", "unknown"], index=0)
        missing_numeric = st.selectbox("Missing numeric values", options=["leave", "median"], index=0)
        auto_augment = st.checkbox("Auto-fill missed safe profiler steps", value=True)

        if st.session_state["dataset_name"]:
            st.divider()
            status = "Cleaned" if st.session_state["cleaned_csv"] else "Raw"
            st.caption(f"Active: `{st.session_state['dataset_name']}` ({status})")
            st.caption(f"Planner: `{PLANNER_MODEL}` | Analyst: `{ANALYST_MODEL}`")

    profile = st.session_state["profile"]
    if profile is None:
        st.info("Upload a CSV in the sidebar or click **Load demo (messy_data.csv)** to get started.")
        return

    tab_profile, tab_clean, tab_ask = st.tabs(["Profile", "Plan & Clean", "Ask & Chart"])

    # --- Tab 1: Profile ---
    with tab_profile:
        info = profile["file_info"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", info["rows"])
        c2.metric("Columns", info["columns"])
        c3.metric("Duplicate Rows", info["duplicate_rows"])
        c4.metric("Blank Rows", info.get("empty_rows", 0))

        st.subheader("Column Health")
        st.dataframe(_column_summary_rows(profile), width="stretch", hide_index=True)

        with st.expander("Sample rows"):
            st.dataframe(pd.DataFrame(profile["sample_rows"]), width="stretch", hide_index=True)
        with st.expander("Raw profile JSON"):
            st.json(profile)

    # --- Tab 2: Plan & Clean ---
    with tab_clean:
        plan: CleaningPlan | None = st.session_state["plan"]
        report = st.session_state["report"]
        cleaned_csv = st.session_state["cleaned_csv"]

        if report is not None and cleaned_csv is not None:
            st.success(
                f"Cleaning complete: **{report['rows_before']} → {report['rows_after']} rows** "
                f"({report['rows_dropped']} dropped, {report['flagged_rows']} flagged). "
                "Download below or switch to **Ask & Chart**."
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Rows Before", report["rows_before"])
            m2.metric("Rows After", report["rows_after"])
            m3.metric("Rows Dropped", report["rows_dropped"])
            m4.metric("Flagged Rows", report["flagged_rows"])

            dl1, dl2 = st.columns(2)
            out_name = f"cleaned_{_safe_filename(st.session_state['dataset_name'])}"
            report_name = f"{Path(st.session_state['dataset_name']).stem}_report.json"
            with dl1:
                st.download_button(
                    "Download cleaned CSV",
                    data=Path(cleaned_csv).read_bytes(),
                    file_name=out_name,
                    mime="text/csv",
                    key="dl_cleaned_csv",
                    type="primary",
                    width="stretch",
                )
            with dl2:
                st.download_button(
                    "Download audit report JSON",
                    data=json.dumps(report, indent=2, ensure_ascii=False),
                    file_name=report_name,
                    mime="application/json",
                    key="dl_report_json",
                    width="stretch",
                )

            with st.expander("Cleaned Preview (first 50 rows)", expanded=True):
                cleaned_df = pd.read_csv(cleaned_csv, dtype=str, keep_default_na=False)
                st.dataframe(cleaned_df.head(50), width="stretch", hide_index=True)

            passed = sum(1 for c in report["verification_checks"] if c["passed"])
            total_checks = len(report["verification_checks"])
            with st.expander(f"Verification Checks ({passed}/{total_checks} passed)", expanded=False):
                checks_df = pd.DataFrame(report["verification_checks"])
                if not checks_df.empty:
                    st.dataframe(checks_df, width="stretch", hide_index=True)

            if report["unaddressed_issues"]:
                with st.expander(f"Unaddressed issues ({len(report['unaddressed_issues'])})", expanded=False):
                    for msg in report["unaddressed_issues"]:
                        st.warning(msg)

            with st.expander(f"Execution Log ({len(report['execution_log'])} steps)", expanded=False):
                log_rows = [
                    {
                        "Source": e.get("source", "plan"),
                        "Column": e["column"],
                        "Action": e["action"],
                        "Status": e["status"],
                        "Changed": e.get("rows_changed", e.get("cells_changed", 0)),
                        "Warnings": "; ".join(e.get("warnings", [])),
                    }
                    for e in report["execution_log"]
                ]
                if log_rows:
                    st.dataframe(log_rows, width="stretch", hide_index=True)

            st.divider()
            st.caption("Want to adjust steps or change the sidebar policy? Re-run below:")

        gen_clicked = False
        run_clicked = False
        if plan is None:
            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                gen_clicked = st.button(
                    f"1. Generate AI Cleaning Plan ({PLANNER_MODEL})",
                    type="primary" if report is None else "secondary",
                    width="stretch",
                )
                st.caption("Uses local AI to propose steps you can review (~1–3 min). Does not change your data yet.")
            with col_btn2:
                run_clicked = st.button("Quick Clean (no AI)", width="stretch")
                st.caption(
                    "Fast (<1 s): removes blank rows, duplicates, extra spaces, mixed case, fake nulls, "
                    "and mixed dates. Does not convert text prices to numbers."
                )
        else:
            col_btn1, col_btn2 = st.columns([2, 1])
            with col_btn1:
                run_clicked = st.button(
                    "2. Apply Selected Steps",
                    type="primary" if report is None else "secondary",
                    width="stretch",
                )
            with col_btn2:
                gen_clicked = st.button(f"Regenerate AI Plan", width="stretch")

        if gen_clicked:
            with st.spinner(f"Running `{PLANNER_MODEL}` locally (may take ~1–3 min on wide CSVs)..."):
                try:
                    _ensure_model_slot(PLANNER_MODEL)
                    new_plan, _ = create_cleaning_plan(profile, model_name=PLANNER_MODEL, think=False)
                    st.session_state["plan"] = new_plan
                    st.session_state["plan_version"] += 1
                    st.session_state["report"] = None
                    st.session_state["cleaned_csv"] = None
                    st.rerun()
                except Exception as exc:
                    _show_ollama_error(exc, PLANNER_MODEL)

        selected_steps = []
        if plan is not None:
            st.info(plan.dataset_summary)
            pv = st.session_state["plan_version"]
            with st.expander(f"Review proposed steps ({len(plan.steps)} steps)", expanded=(report is None)):
                for i, step in enumerate(plan.steps):
                    checked = st.checkbox(
                        f"**{step.column}** — `{step.action}`: {step.issue}",
                        value=True,
                        key=f"step_{pv}_{i}",
                        help=step.details,
                    )
                    if checked:
                        selected_steps.append(step)

        if run_clicked:
            filtered_plan = (
                CleaningPlan(dataset_summary=plan.dataset_summary, steps=selected_steps)
                if plan is not None
                else CleaningPlan(dataset_summary="Deterministic cleaning only.", steps=[])
            )
            in_path = Path(st.session_state["raw_csv"])
            safe_name = _safe_filename(st.session_state["dataset_name"])
            out_path = Path(st.session_state["session_dir"]) / f"cleaned_{safe_name}"
            with st.spinner("Applying cleaning steps and verifying diff..."):
                try:
                    new_report = execute_cleaning_plan(
                        in_path,
                        out_path,
                        filtered_plan,
                        dayfirst=dayfirst,
                        missing_text=missing_text,
                        missing_numeric=missing_numeric,
                        auto_augment=auto_augment,
                    )
                    st.session_state["cleaned_csv"] = str(out_path)
                    st.session_state["report"] = new_report
                    # Clear stale Q&A answers whenever a fresh cleaning run completes.
                    st.session_state["qa_history"] = []
                    st.rerun()
                except Exception as exc:
                    st.error(f"Cleaning failed: {exc}")

    # --- Tab 3: Ask & Chart ---
    with tab_ask:
        active_csv = st.session_state["cleaned_csv"] or st.session_state["raw_csv"]
        source_label = "Cleaned" if st.session_state["cleaned_csv"] else "Raw"
        st.caption(f"Querying **{source_label}** CSV (`{st.session_state['dataset_name']}`) via `{ANALYST_MODEL}` + DuckDB sandbox.")

        with st.form("ask_form", clear_on_submit=True):
            question = st.text_input(
                "Ask a question about your dataset",
                placeholder="e.g., total revenue by city excluding flagged rows",
            )
            submit_col, _ = st.columns([1, 4])
            submitted = submit_col.form_submit_button("Ask", type="primary", width="stretch")

        if submitted and question.strip():
            with st.spinner(f"Querying DuckDB via `{ANALYST_MODEL}`..."):
                try:
                    _ensure_model_slot(ANALYST_MODEL)
                    out = ask_dataset(active_csv, question.strip(), model_name=ANALYST_MODEL)
                    entry_id = st.session_state["qa_next_id"]
                    st.session_state["qa_next_id"] += 1
                    st.session_state["qa_history"].insert(
                        0,
                        {"id": entry_id, "source_label": source_label, **out},
                    )
                except Exception as exc:
                    _show_ollama_error(exc, ANALYST_MODEL)

        if st.session_state["qa_history"]:
            if st.button("Clear Q&A history", key="clear_qa"):
                st.session_state["qa_history"] = []
                st.rerun()

        for entry in st.session_state["qa_history"]:
            with st.container(border=True):
                st.markdown(f"**Q:** {entry['question']}  \n*Source: {entry['source_label']}*")
                if not entry["ok"]:
                    st.error(entry["result"].get("error", "Query failed."))
                else:
                    if entry.get("explanation"):
                        st.write(entry["explanation"])
                    fig = entry.get("figure")
                    if fig is not None:
                        st.plotly_chart(fig, width="stretch", key=f"qa_chart_{entry['id']}")
                    elif entry.get("chart_warning"):
                        st.info(entry["chart_warning"])
                    res = entry["result"]
                    if res.get("rows"):
                        st.dataframe(
                            pd.DataFrame(res["rows"], columns=res["columns"]),
                            width="stretch",
                            hide_index=True,
                        )
                        if res.get("truncated"):
                            st.caption(f"Showing first {res['row_count']} rows (truncated).")
                with st.expander("SQL & attempts"):
                    if entry.get("sql"):
                        st.code(entry["sql"], language="sql")
                    st.json(entry.get("attempts", []))


if __name__ == "__main__":
    main()
