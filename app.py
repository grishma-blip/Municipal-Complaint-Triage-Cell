"""Streamlit web application for Ambergate Municipal Complaint Triage Cell."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from src.complaint_classifier import ClassificationResult, ComplaintClassifier
from src.dataset_generator import DEPARTMENTS, PRIORITIES, generate_datasets
from src.evaluation import (
    EvaluationRunResult,
    StrategyEvaluationMetrics,
    build_comparison_dataframe,
    run_evaluation,
    select_evaluation_split,
)
from src.llm_client import (
    DEFAULT_GEMINI_MODEL,
    DemoLLMClient,
    GeminiLLMClient,
    get_gemini_config,
)
from src.prompt_strategies import STRATEGY_DESCRIPTIONS, STRATEGY_KEYS, STRATEGY_LABELS

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "complaints.csv"
SAMPLE_DATASET_PATH = PROJECT_ROOT / "dataset" / "sample_complaints.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
PROMPTS_DIR = PROJECT_ROOT / "prompts"

PRIORITY_COLORS = {
    "High": "#DC2626",
    "Medium": "#D97706",
    "Low": "#059669",
    "Invalid / Unexpected": "#6B7280",
}

PRIORITY_BG_COLORS = {
    "High": "#FEE2E2",
    "Medium": "#FEF3C7",
    "Low": "#D1FAE5",
    "Invalid / Unexpected": "#F3F4F6",
}


def ensure_datasets_exist() -> None:
    """Ensure the synthetic dataset CSV files exist on disk."""
    if not DATASET_PATH.exists() or not SAMPLE_DATASET_PATH.exists():
        generate_datasets(DATASET_PATH.parent)


@st.cache_data
def load_dataset(path_str: str) -> pd.DataFrame:
    """Load a complaint CSV file cleanly."""
    return pd.read_csv(path_str, dtype=str).fillna("Not Provided")


def _load_saved_eval_from_disk(mode_slug: str) -> Optional[EvaluationRunResult]:
    """Rehydrate a previously saved EvaluationRunResult from results/ if present."""
    report_path = RESULTS_DIR / f"evaluation_report_{mode_slug}.json"
    summary_path = RESULTS_DIR / f"evaluation_summary_{mode_slug}.csv"
    predictions_path = RESULTS_DIR / f"evaluation_predictions_{mode_slug}.csv"
    if not (report_path.exists() and summary_path.exists() and predictions_path.exists()):
        return None

    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        summary_df = pd.read_csv(summary_path, keep_default_na=False)
        predictions_df = pd.read_csv(predictions_path, keep_default_na=False)
        strategy_metrics: Dict[str, StrategyEvaluationMetrics] = {}
        for key, m in payload.get("metrics", {}).items():
            strategy_metrics[key] = StrategyEvaluationMetrics(
                strategy=key,
                strategy_label=m["strategy_label"],
                total_records=m["total_records"],
                successful_predictions=m["successful_predictions"],
                failed_api_requests=m["failed_api_requests"],
                valid_json_predictions=m["valid_json_predictions"],
                department_accuracy=m["department_accuracy"],
                department_precision=m["department_precision"],
                department_recall=m["department_recall"],
                department_f1=m["department_f1"],
                priority_accuracy=m["priority_accuracy"],
                priority_precision=m["priority_precision"],
                priority_recall=m["priority_recall"],
                priority_f1=m["priority_f1"],
                location_accuracy=m["location_accuracy"],
                date_accuracy=m["date_accuracy"],
                reference_accuracy=m["reference_accuracy"],
                avg_response_time_sec=m["avg_response_time_sec"],
                total_processing_time_sec=m["total_processing_time_sec"],
                department_confusion_matrix=m["department_confusion_matrix"],
                priority_confusion_matrix=m["priority_confusion_matrix"],
                department_report=m.get("department_report", {}),
                priority_report=m.get("priority_report", {}),
                api_errors=m.get("api_errors", []),
            )

        return EvaluationRunResult(
            mode_label=payload["mode_label"],
            is_demo=payload["is_demo"],
            model_name=payload["model_name"],
            random_seed=payload["random_seed"],
            evaluated_count=payload["evaluated_count"],
            timestamp_utc=payload["timestamp_utc"],
            strategy_metrics=strategy_metrics,
            predictions_df=predictions_df,
            summary_df=summary_df,
            best_strategy_key=payload["best_strategy_key"],
            best_strategy_label=payload["best_strategy_label"],
            rate_limit_stopped=payload.get("rate_limit_stopped", False),
            saved_files={
                "summary_csv": str(summary_path),
                "predictions_csv": str(predictions_path),
                "report_json": str(report_path),
            },
        )
    except Exception:  # noqa: BLE001 - guard against corrupted local cache files
        return None


def _inject_styles() -> None:
    """Apply clean, modern styling to cards, badges, and headers."""
    st.markdown(
        """
        <style>
        .main-header {
            padding: 1rem 1.25rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%);
            color: #F8FAFC;
            margin-bottom: 1.25rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            font-size: 1rem;
            color: #CBD5E1;
        }
        .priority-badge {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.85rem;
        }
        .strategy-card {
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1rem;
            background-color: #FFFFFF;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _priority_badge_html(priority: str) -> str:
    fg = PRIORITY_COLORS.get(priority, "#374151")
    bg = PRIORITY_BG_COLORS.get(priority, "#F3F4F6")
    return (
        f'<span class="priority-badge" style="color:{fg}; background-color:{bg}; '
        f'border: 1px solid {fg}33;">{priority} Priority</span>'
    )


def _build_active_client(use_demo: bool, model_name: str):
    if use_demo:
        return DemoLLMClient()
    return GeminiLLMClient(model=model_name)


def render_sidebar() -> tuple[str, bool, str]:
    """Render navigation and execution mode controls in the sidebar."""
    cfg = get_gemini_config()

    st.sidebar.markdown("## Ambergate Triage Cell")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard",
            "Complaint Analysis",
            "Prompt Strategy Comparison",
            "Dataset Explorer",
            "Evaluation Results",
        ],
    )

    st.sidebar.divider()
    st.sidebar.markdown("### Execution Mode")

    if cfg["has_api_key"]:
        mode_choice = st.sidebar.radio(
            "LLM Backend",
            ["Live Gemini API", "Demo Mode (Simulated)"],
            index=0,
            help="Switch to Demo Mode anytime to run offline without consuming API quota.",
        )
        use_demo = mode_choice != "Live Gemini API"
        st.sidebar.success("GEMINI_API_KEY detected in environment.")
    else:
        st.sidebar.warning(
            "No GEMINI_API_KEY configured. Running in **Demo Mode (Simulated)**."
        )
        st.sidebar.caption(
            "To enable live Gemini API calls, copy `.env.example` to `.env` and add your `GEMINI_API_KEY`."
        )
        use_demo = True

    model_options = [cfg["model"], "gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]
    deduped_models = list(dict.fromkeys([m for m in model_options if m]))
    selected_model = st.sidebar.selectbox(
        "Gemini Model (shared across all 3 strategies)",
        options=deduped_models,
        index=0,
        disabled=use_demo,
    )

    if use_demo:
        st.sidebar.info(
            "Demo Mode produces simulated local responses and is always labeled separately from live Gemini API results."
        )

    return page, use_demo, selected_model


def render_dashboard(df: pd.DataFrame) -> None:
    """PAGE 1: Dataset overview metrics and interactive Plotly visualizations."""
    st.subheader("Municipal Complaint Dataset Overview")
    st.info(
        "Dataset Notice: These records are artificially generated synthetic municipal complaints created for academic testing and demonstration — not actual government data."
    )

    total_complaints = len(df)
    num_departments = df["actual_department"].nunique()
    high_count = int((df["actual_priority"] == "High").sum())
    medium_count = int((df["actual_priority"] == "Medium").sum())
    low_count = int((df["actual_priority"] == "Low").sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Complaints", total_complaints)
    c2.metric("Departments", num_departments)
    c3.metric("High Priority", high_count)
    c4.metric("Medium Priority", medium_count)
    c5.metric("Low Priority", low_count)

    st.divider()

    col_left, col_right = st.columns(2)

    dept_counts = (
        df["actual_department"]
        .value_counts()
        .reindex(DEPARTMENTS, fill_value=0)
        .reset_index()
    )
    dept_counts.columns = ["Department", "Complaints"]

    with col_left:
        fig_dept_bar = px.bar(
            dept_counts,
            x="Complaints",
            y="Department",
            orientation="h",
            title="Complaints by Department",
            color="Complaints",
            color_continuous_scale="Blues",
            text="Complaints",
        )
        fig_dept_bar.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
        st.plotly_chart(fig_dept_bar, width="stretch")

    prio_counts = (
        df["actual_priority"]
        .value_counts()
        .reindex(PRIORITIES, fill_value=0)
        .reset_index()
    )
    prio_counts.columns = ["Priority", "Complaints"]

    with col_right:
        fig_prio_bar = px.bar(
            prio_counts,
            x="Priority",
            y="Complaints",
            title="Complaints by Priority",
            color="Priority",
            color_discrete_map=PRIORITY_COLORS,
            text="Complaints",
        )
        fig_prio_bar.update_layout(showlegend=False)
        st.plotly_chart(fig_prio_bar, width="stretch")

    col_dist_1, col_dist_2 = st.columns(2)

    with col_dist_1:
        dept_prio = (
            df.groupby(["actual_department", "actual_priority"])
            .size()
            .reset_index(name="Count")
        )
        fig_dept_dist = px.bar(
            dept_prio,
            x="actual_department",
            y="Count",
            color="actual_priority",
            color_discrete_map=PRIORITY_COLORS,
            title="Department Distribution by Priority Breakdown",
            barmode="stack",
            labels={"actual_department": "Department", "actual_priority": "Priority"},
        )
        fig_dept_dist.update_xaxes(tickangle=35)
        st.plotly_chart(fig_dept_dist, width="stretch")

    with col_dist_2:
        fig_prio_pie = px.pie(
            prio_counts,
            names="Priority",
            values="Complaints",
            hole=0.45,
            title="Priority Distribution Share",
            color="Priority",
            color_discrete_map=PRIORITY_COLORS,
        )
        st.plotly_chart(fig_prio_pie, width="stretch")


def _render_strategy_card(res: ClassificationResult) -> None:
    """Render one prompting strategy result card cleanly, separating API errors."""
    st.markdown(f"#### {res.strategy_label}")
    if res.is_demo:
        st.caption("Mode: Demo Mode (Simulated — Not Live Gemini API)")
    else:
        st.caption(f"Mode: Live Gemini API (`{res.model_name}`)")

    if not res.success:
        st.error(
            f"**API / Input Error ({res.error_type or 'error'})**\n\n{res.error_message}"
        )
        return

    ext = res.extracted
    if ext is None:
        st.error("Unexpected empty extraction payload.")
        return

    if not ext.is_valid_json:
        st.warning(f"Malformed JSON returned by model: {ext.parse_error}")

    if ext.validation_warnings:
        for warn in ext.validation_warnings:
            st.warning(warn)

    st.markdown(_priority_badge_html(ext.priority), unsafe_allow_html=True)
    st.markdown(f"**Department:** `{ext.department}`")
    st.markdown(f"**Location:** {ext.location}")
    st.markdown(f"**Complaint Date:** {ext.complaint_date}")
    st.markdown(f"**Reference Number:** `{ext.reference_number}`")
    st.markdown(f"**Summary:** {ext.summary}")
    st.info(f"**Decision Explanation:** {ext.decision_explanation}")
    st.caption(f"Response Time: {res.latency_seconds:.3f}s")

    with st.expander("View Raw JSON Output"):
        st.code(res.raw_response, language="json")


def render_complaint_analysis(use_demo: bool, model_name: str) -> None:
    """PAGE 2: Live single-complaint side-by-side comparison across all 3 strategies."""
    st.subheader("Citizen Complaint Analysis (Side-by-Side Strategy Comparison)")

    if use_demo:
        st.warning(
            "Currently running in **Demo Mode (Simulated)**. Responses below are locally simulated and are NOT generated by the live Google Gemini API."
        )

    presets = {
        "Major Water Leakage (All Fields)": (
            "There is a major water leakage near Sector 15, Navi Mumbai. "
            "Complaint reference number MC1023. Reported on 4 December 2026."
        ),
        "Exposed Electrical Wires (Missing Date)": (
            "Exposed live copper wires hanging low outside Silvercreek Enclave Gate 2, "
            "sparking whenever wind blows. Please send emergency team! Ref #AG-4091."
        ),
        "Routine Park Inquiry (Missing Location & Ref)": (
            "Could the parks office share the weekend community yoga booking rules? "
            "Sent on 2026-11-18."
        ),
    }

    st.markdown("**Quick Sample Complaints:**")
    btn_cols = st.columns(len(presets))
    for col, (label, sample_text) in zip(btn_cols, presets.items()):
        if col.button(label, width="stretch"):
            st.session_state["complaint_input"] = sample_text

    complaint_text = st.text_area(
        "Enter Citizen Complaint Text",
        key="complaint_input",
        height=130,
        placeholder="Describe the municipal issue including any location, date, and reference number...",
    )

    if st.button("Analyze Complaint", type="primary"):
        if not complaint_text or not complaint_text.strip():
            st.error("Please enter a non-empty citizen complaint before clicking Analyze Complaint.")
            return

        client = _build_active_client(use_demo=use_demo, model_name=model_name)
        classifier = ComplaintClassifier(client=client, prompts_dir=PROMPTS_DIR)

        with st.spinner("Running Zero-Shot, Few-Shot, and CoT-Style strategies independently..."):
            results = classifier.compare_strategies(complaint_text)

        st.session_state["last_single_analysis"] = results

    saved_results: Optional[Dict[str, ClassificationResult]] = st.session_state.get(
        "last_single_analysis"
    )
    if saved_results:
        st.divider()
        cols = st.columns(3)
        for col, key in zip(cols, STRATEGY_KEYS):
            with col:
                _render_strategy_card(saved_results[key])


def render_strategy_comparison(
    full_df: pd.DataFrame,
    sample_df: pd.DataFrame,
    use_demo: bool,
    model_name: str,
) -> None:
    """PAGE 3: Scientific comparison across Zero-Shot, Few-Shot, and CoT-Style."""
    st.subheader("Prompt Strategy Comparison & Benchmark")

    with st.expander("Prompt Strategy Designs", expanded=False):
        for key in STRATEGY_KEYS:
            st.markdown(f"- **{STRATEGY_LABELS[key]}**: {STRATEGY_DESCRIPTIONS[key]}")

    col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns(4)
    dataset_choice = col_cfg1.selectbox(
        "Evaluation Dataset",
        ["Stratified Test Split (Full Dataset)", "Quick Sample Dataset (18 records)"],
    )
    random_seed = col_cfg2.number_input("Random Seed", min_value=1, max_value=9999, value=42)
    test_ratio = col_cfg3.slider("Test Split Fraction", min_value=0.1, max_value=1.0, value=0.25, step=0.05)
    max_records = col_cfg4.number_input(
        "Max Records (0 = all in split)",
        min_value=0,
        max_value=200,
        value=0,
        help="Cap records during live API runs to stay within free-tier rate limits.",
    )

    source_df = full_df if dataset_choice.startswith("Stratified") else sample_df
    eval_df = select_evaluation_split(
        source_df,
        test_size=1.0 if dataset_choice.startswith("Quick") else float(test_ratio),
        random_seed=int(random_seed),
        max_records=int(max_records) if max_records > 0 else None,
    )
    st.caption(
        f"Selected evaluation set: **{len(eval_df)} complaints** "
        f"({len(eval_df) * 3} total strategy evaluations). All three strategies evaluate the exact same records."
    )

    if st.button("Run Strategy Evaluation", type="primary"):
        client = _build_active_client(use_demo=use_demo, model_name=model_name)
        progress_bar = st.progress(0, text="Starting evaluation...")

        def _on_progress(done: int, total: int, msg: str) -> None:
            pct = int((done / max(total, 1)) * 100)
            progress_bar.progress(pct, text=f"Evaluating {msg} ({done}/{total})")

        run_res = run_evaluation(
            eval_df=eval_df,
            client=client,
            random_seed=int(random_seed),
            results_dir=RESULTS_DIR,
            prompts_dir=PROMPTS_DIR,
            progress_callback=_on_progress,
        )
        progress_bar.empty()
        st.session_state["latest_eval_result"] = run_res

    run_res: Optional[EvaluationRunResult] = st.session_state.get("latest_eval_result")
    if run_res is None:
        # Load prior saved run for the active mode if available
        mode_slug = "demo" if use_demo else "live"
        run_res = _load_saved_eval_from_disk(mode_slug)
        if run_res is not None:
            st.session_state["latest_eval_result"] = run_res

    if run_res is None:
        st.info(
            "Click **Run Strategy Evaluation** above to measure Zero-Shot, Few-Shot, and CoT-Style performance on the selected split."
        )
        return

    if run_res.is_demo:
        st.warning(
            f"Showing **Demo Mode (Simulated)** evaluation results from `{run_res.timestamp_utc}` "
            f"(Seed: {run_res.random_seed}, {run_res.evaluated_count} complaints). "
            "These metrics reflect simulated local Demo Mode predictions, NOT live Gemini API calls."
        )
    else:
        st.success(
            f"Showing **Live Gemini API (`{run_res.model_name}`)** evaluation results from `{run_res.timestamp_utc}` "
            f"(Seed: {run_res.random_seed}, {run_res.evaluated_count} complaints)."
        )

    if run_res.rate_limit_stopped:
        st.error(
            "Evaluation stopped early because the Gemini API rate limit was reached. Completed results were preserved."
        )

    st.success(
        f"**Best-Performing Strategy (by measured composite score):** {run_res.best_strategy_label}"
    )

    st.markdown("### Side-by-Side Comparison Table")
    st.dataframe(run_res.summary_df, width="stretch", hide_index=True)

    # Build numeric dataframe for charts
    chart_rows = []
    for key in STRATEGY_KEYS:
        m = run_res.strategy_metrics.get(key)
        if not m:
            continue
        chart_rows.append(
            {
                "Strategy": m.strategy_label,
                "Department Accuracy": round(m.department_accuracy * 100, 2),
                "Priority Accuracy": round(m.priority_accuracy * 100, 2),
                "Department F1-Score": round(m.department_f1 * 100, 2),
                "Priority F1-Score": round(m.priority_f1 * 100, 2),
                "Location Accuracy": round(m.location_accuracy * 100, 2),
                "Date Accuracy": round(m.date_accuracy * 100, 2),
                "Reference Accuracy": round(m.reference_accuracy * 100, 2),
                "Avg Response Time (s)": round(m.avg_response_time_sec, 4),
            }
        )
    chart_df = pd.DataFrame(chart_rows)

    c_left, c_right = st.columns(2)
    with c_left:
        acc_melted = chart_df.melt(
            id_vars="Strategy",
            value_vars=[
                "Department Accuracy",
                "Priority Accuracy",
                "Location Accuracy",
                "Date Accuracy",
                "Reference Accuracy",
            ],
            var_name="Metric",
            value_name="Score (%)",
        )
        fig_acc = px.bar(
            acc_melted,
            x="Metric",
            y="Score (%)",
            color="Strategy",
            barmode="group",
            title="Accuracy Comparison Across Tasks (%)",
            range_y=[0, 105],
        )
        st.plotly_chart(fig_acc, width="stretch")

    with c_right:
        f1_melted = chart_df.melt(
            id_vars="Strategy",
            value_vars=["Department F1-Score", "Priority F1-Score"],
            var_name="Metric",
            value_name="Macro F1 (%)",
        )
        fig_f1 = px.bar(
            f1_melted,
            x="Metric",
            y="Macro F1 (%)",
            color="Strategy",
            barmode="group",
            title="Macro F1-Score Comparison (%)",
            range_y=[0, 105],
        )
        st.plotly_chart(fig_f1, width="stretch")

    fig_time = px.bar(
        chart_df,
        x="Strategy",
        y="Avg Response Time (s)",
        color="Strategy",
        title="Average Response Time per Complaint (seconds)",
        text="Avg Response Time (s)",
    )
    st.plotly_chart(fig_time, width="stretch")

    st.markdown("### Confusion Matrices")
    cm_strategy = st.selectbox(
        "Select Strategy to Inspect Confusion Matrices",
        options=STRATEGY_KEYS,
        format_func=lambda k: STRATEGY_LABELS[k],
    )
    selected_m = run_res.strategy_metrics[cm_strategy]
    cm_c1, cm_c2 = st.columns(2)
    with cm_c1:
        short_depts = [d.replace("Sanitation and Waste Management", "Sanitation & Waste").replace("Other / General Administration", "Other / Gen Admin") for d in DEPARTMENTS]
        fig_cm_dept = px.imshow(
            selected_m.department_confusion_matrix,
            x=short_depts,
            y=short_depts,
            text_auto=True,
            color_continuous_scale="Blues",
            title=f"{selected_m.strategy_label} — Department Confusion Matrix",
            labels={"x": "Predicted", "y": "Actual"},
        )
        fig_cm_dept.update_xaxes(tickangle=35)
        st.plotly_chart(fig_cm_dept, width="stretch")

    with cm_c2:
        fig_cm_prio = px.imshow(
            selected_m.priority_confusion_matrix,
            x=PRIORITIES,
            y=PRIORITIES,
            text_auto=True,
            color_continuous_scale="Teal",
            title=f"{selected_m.strategy_label} — Priority Confusion Matrix",
            labels={"x": "Predicted", "y": "Actual"},
        )
        st.plotly_chart(fig_cm_prio, width="stretch")


def render_dataset_explorer(df: pd.DataFrame) -> None:
    """PAGE 4: Search, filter, inspect individual records, and download CSV."""
    st.subheader("Synthetic Complaint Dataset Explorer")
    st.caption(
        "Note: Synthetic dataset created for academic evaluation and prompt benchmarking."
    )

    f1, f2, f3 = st.columns([2, 1.5, 1])
    search_query = f1.text_input(
        "Search complaints (text, ID, location, or reference number)",
        placeholder="e.g., water, CMP-012, Ward 4...",
    )
    dept_filter = f2.multiselect("Filter by Department", options=DEPARTMENTS, default=[])
    prio_filter = f3.multiselect("Filter by Priority", options=PRIORITIES, default=[])

    filtered = df.copy()
    if dept_filter:
        filtered = filtered[filtered["actual_department"].isin(dept_filter)]
    if prio_filter:
        filtered = filtered[filtered["actual_priority"].isin(prio_filter)]
    if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            filtered["complaint_id"].str.lower().str.contains(q, na=False)
            | filtered["complaint_text"].str.lower().str.contains(q, na=False)
            | filtered["actual_location"].str.lower().str.contains(q, na=False)
            | filtered["actual_reference_number"].str.lower().str.contains(q, na=False)
        )
        filtered = filtered[mask]

    st.markdown(f"Showing **{len(filtered)}** of **{len(df)}** records.")
    st.dataframe(filtered, width="stretch", hide_index=True)

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Dataset as CSV",
        data=csv_bytes,
        file_name="ambergate_filtered_complaints.csv",
        mime="text/csv",
    )

    if not filtered.empty:
        st.divider()
        st.markdown("### Inspect Individual Record")
        selected_id = st.selectbox(
            "Select Complaint ID",
            options=filtered["complaint_id"].tolist(),
        )
        rec = filtered[filtered["complaint_id"] == selected_id].iloc[0]
        ic1, ic2 = st.columns([2, 1])
        with ic1:
            st.markdown(f"**Complaint ID:** `{rec['complaint_id']}`")
            st.info(rec["complaint_text"])
        with ic2:
            st.markdown(_priority_badge_html(rec["actual_priority"]), unsafe_allow_html=True)
            st.markdown(f"**Department:** {rec['actual_department']}")
            st.markdown(f"**Location:** {rec['actual_location']}")
            st.markdown(f"**Date:** {rec['actual_date']}")
            st.markdown(f"**Reference #:** `{rec['actual_reference_number']}`")


def render_evaluation_results(use_demo: bool) -> None:
    """PAGE 5: Detailed per-class metrics, downloadable reports, and evaluation limitations."""
    st.subheader("Detailed Evaluation Results & Reports")

    run_res: Optional[EvaluationRunResult] = st.session_state.get("latest_eval_result")
    if run_res is None:
        mode_slug = "demo" if use_demo else "live"
        run_res = _load_saved_eval_from_disk(mode_slug)

    if run_res is None:
        st.info(
            "No evaluation results found yet for this mode. Go to **Prompt Strategy Comparison** and click **Run Strategy Evaluation**."
        )
    else:
        st.markdown(
            f"**Evaluation Mode:** `{run_res.mode_label}` | "
            f"**Evaluated Complaints:** `{run_res.evaluated_count}` | "
            f"**Random Seed:** `{run_res.random_seed}` | "
            f"**Best Strategy:** `{run_res.best_strategy_label}`"
        )

        st.markdown("### Downloadable Evaluation Reports")
        d1, d2 = st.columns(2)
        d1.download_button(
            label="Download Summary Comparison CSV",
            data=run_res.summary_df.to_csv(index=False).encode("utf-8"),
            file_name=f"evaluation_summary_{'demo' if run_res.is_demo else 'live'}.csv",
            mime="text/csv",
        )
        d2.download_button(
            label="Download Per-Complaint Predictions CSV",
            data=run_res.predictions_df.to_csv(index=False).encode("utf-8"),
            file_name=f"evaluation_predictions_{'demo' if run_res.is_demo else 'live'}.csv",
            mime="text/csv",
        )

        st.divider()
        st.markdown("### Per-Class Classification Reports")
        tab_objs = st.tabs([STRATEGY_LABELS[k] for k in STRATEGY_KEYS if k in run_res.strategy_metrics])
        active_keys = [k for k in STRATEGY_KEYS if k in run_res.strategy_metrics]
        for tab, key in zip(tab_objs, active_keys):
            with tab:
                m = run_res.strategy_metrics[key]
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Successful API Calls", f"{m.successful_predictions}/{m.total_records}")
                mc2.metric("Failed API Calls", m.failed_api_requests)
                mc3.metric("Valid JSON Outputs", f"{m.valid_json_predictions}/{m.successful_predictions or 0}")
                mc4.metric("Total Time (s)", f"{m.total_processing_time_sec:.3f}s")

                if m.department_report:
                    st.markdown("**Department Classification Report**")
                    dept_rep_df = pd.DataFrame(m.department_report).transpose().round(4)
                    st.dataframe(dept_rep_df, width="stretch")

                if m.priority_report:
                    st.markdown("**Priority Classification Report**")
                    prio_rep_df = pd.DataFrame(m.priority_report).transpose().round(4)
                    st.dataframe(prio_rep_df, width="stretch")

                if m.api_errors:
                    st.markdown("**API Errors Recorded (Excluded from Classification Accuracy)**")
                    st.dataframe(pd.DataFrame(m.api_errors), width="stretch", hide_index=True)

        st.divider()
        st.markdown("### Per-Complaint Predictions Log")
        st.dataframe(run_res.predictions_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("### Limitations of This Evaluation")
    st.markdown(
        """
        1. **Synthetic Dataset Scope:** Although the 162-record dataset includes spelling variations, informal phrasing, and missing fields, it is artificially generated and cannot capture every nuance of real municipal intake logs.
        2. **Single-Department Ground Truth:** Each complaint maps to a single primary department, whereas real-world citizen reports occasionally span multiple departments (e.g., flooded road affecting electricity).
        3. **Exact-Match Extraction Sensitivity:** Location and reference number evaluation relies on normalized string matching; minor phrasing differences (such as omitting a secondary landmark) are penalized even when practically useful.
        4. **Demo Mode vs. Live LLM Behavior:** Demo Mode uses deterministic local simulation so the application remains testable offline without an API key; true semantic reasoning differences between Zero-Shot, Few-Shot, and CoT-Style only appear when evaluated against the live Gemini API.
        5. **Network & Rate-Limit Variability:** Live response times depend on network conditions and Google Gemini API server load, and free-tier quotas may limit large batch evaluations.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="Ambergate Municipal Complaint Triage Cell",
        page_icon="🏛️",
        layout="wide",
    )
    _inject_styles()
    ensure_datasets_exist()

    full_df = load_dataset(str(DATASET_PATH))
    sample_df = load_dataset(str(SAMPLE_DATASET_PATH))

    st.markdown(
        """
        <div class="main-header">
            <h1>Ambergate Municipal Complaint Triage Cell</h1>
            <p>AI-Powered Citizen Complaint Classification and Prompt Strategy Evaluation</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page, use_demo, model_name = render_sidebar()

    if page == "Dashboard":
        render_dashboard(full_df)
    elif page == "Complaint Analysis":
        render_complaint_analysis(use_demo=use_demo, model_name=model_name)
    elif page == "Prompt Strategy Comparison":
        render_strategy_comparison(
            full_df=full_df,
            sample_df=sample_df,
            use_demo=use_demo,
            model_name=model_name,
        )
    elif page == "Dataset Explorer":
        render_dataset_explorer(full_df)
    elif page == "Evaluation Results":
        render_evaluation_results(use_demo=use_demo)


if __name__ == "__main__":
    main()
