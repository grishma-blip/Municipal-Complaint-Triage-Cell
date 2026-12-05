"""Evaluation framework comparing Zero-Shot, Few-Shot, and CoT-Style strategies."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from src.complaint_classifier import ClassificationResult, ComplaintClassifier
from src.data_extractor import (
    normalize_date_for_eval,
    normalize_location_for_eval,
    normalize_reference_for_eval,
)
from src.dataset_generator import DEPARTMENTS, PRIORITIES
from src.llm_client import BaseLLMClient
from src.prompt_strategies import STRATEGY_KEYS, STRATEGY_LABELS


@dataclass
class StrategyEvaluationMetrics:
    """Computed metrics for a single prompting strategy over the same evaluation split."""

    strategy: str
    strategy_label: str
    total_records: int
    successful_predictions: int
    failed_api_requests: int
    valid_json_predictions: int
    department_accuracy: float
    department_precision: float
    department_recall: float
    department_f1: float
    priority_accuracy: float
    priority_precision: float
    priority_recall: float
    priority_f1: float
    location_accuracy: float
    date_accuracy: float
    reference_accuracy: float
    avg_response_time_sec: float
    total_processing_time_sec: float
    department_confusion_matrix: List[List[int]] = field(default_factory=list)
    priority_confusion_matrix: List[List[int]] = field(default_factory=list)
    department_report: Dict[str, Any] = field(default_factory=dict)
    priority_report: Dict[str, Any] = field(default_factory=dict)
    api_errors: List[Dict[str, str]] = field(default_factory=list)

    def composite_score(self) -> float:
        """Balanced summary score used only to rank strategies objectively from measured metrics."""
        return (
            0.35 * self.department_f1
            + 0.30 * self.priority_f1
            + 0.15 * self.department_accuracy
            + 0.10 * self.priority_accuracy
            + 0.10 * ((self.location_accuracy + self.date_accuracy + self.reference_accuracy) / 3.0)
        )


@dataclass
class EvaluationRunResult:
    """Full output of an evaluation run across all strategies."""

    mode_label: str
    is_demo: bool
    model_name: str
    random_seed: int
    evaluated_count: int
    timestamp_utc: str
    strategy_metrics: Dict[str, StrategyEvaluationMetrics]
    predictions_df: pd.DataFrame
    summary_df: pd.DataFrame
    best_strategy_key: str
    best_strategy_label: str
    rate_limit_stopped: bool = False
    saved_files: Dict[str, str] = field(default_factory=dict)


def select_evaluation_split(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_seed: int = 42,
    max_records: Optional[int] = None,
) -> pd.DataFrame:
    """Select a reproducible, stratified evaluation split shared by all three strategies."""
    if df.empty:
        return df.copy()

    if test_size >= 1.0 or len(df) < 18:
        eval_df = df.copy()
    else:
        stratify_col = df["actual_department"] if df["actual_department"].value_counts().min() >= 2 else None
        _, eval_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_seed,
            stratify=stratify_col,
        )

    eval_df = eval_df.sort_values("complaint_id").reset_index(drop=True)
    if max_records is not None and max_records > 0 and max_records < len(eval_df):
        eval_df = eval_df.iloc[:max_records].copy().reset_index(drop=True)
    return eval_df


def compute_strategy_metrics(
    strategy: str,
    records_df: pd.DataFrame,
    results: List[ClassificationResult],
    total_processing_time_sec: float,
) -> StrategyEvaluationMetrics:
    """Compute classification, extraction, and latency metrics from predictions.

    Failed API calls are tracked separately in `failed_api_requests` and are NOT
    counted as classification mistakes.
    """
    label = STRATEGY_LABELS.get(strategy, strategy)
    total_records = len(records_df)

    y_true_dept: List[str] = []
    y_pred_dept: List[str] = []
    y_true_prio: List[str] = []
    y_pred_prio: List[str] = []
    loc_matches: List[bool] = []
    date_matches: List[bool] = []
    ref_matches: List[bool] = []
    latencies: List[float] = []
    api_errors: List[Dict[str, str]] = []
    valid_json_count = 0

    for idx, res in enumerate(results):
        row = records_df.iloc[idx]
        if not res.success or res.extracted is None:
            api_errors.append(
                {
                    "complaint_id": str(row["complaint_id"]),
                    "error_type": str(res.error_type or "api_error"),
                    "error_message": str(res.error_message or "Unknown API error"),
                }
            )
            continue

        latencies.append(res.latency_seconds)
        if res.extracted.is_valid_json:
            valid_json_count += 1

        y_true_dept.append(str(row["actual_department"]))
        y_pred_dept.append(res.extracted.department)

        y_true_prio.append(str(row["actual_priority"]))
        y_pred_prio.append(res.extracted.priority)

        loc_matches.append(
            normalize_location_for_eval(res.extracted.location)
            == normalize_location_for_eval(str(row["actual_location"]))
        )
        date_matches.append(
            normalize_date_for_eval(res.extracted.complaint_date)
            == normalize_date_for_eval(str(row["actual_date"]))
        )
        ref_matches.append(
            normalize_reference_for_eval(res.extracted.reference_number)
            == normalize_reference_for_eval(str(row["actual_reference_number"]))
        )

    success_count = len(y_true_dept)
    failed_count = len(api_errors)

    if success_count == 0:
        empty_dept_cm = [[0] * len(DEPARTMENTS) for _ in DEPARTMENTS]
        empty_prio_cm = [[0] * len(PRIORITIES) for _ in PRIORITIES]
        return StrategyEvaluationMetrics(
            strategy=strategy,
            strategy_label=label,
            total_records=total_records,
            successful_predictions=0,
            failed_api_requests=failed_count,
            valid_json_predictions=0,
            department_accuracy=0.0,
            department_precision=0.0,
            department_recall=0.0,
            department_f1=0.0,
            priority_accuracy=0.0,
            priority_precision=0.0,
            priority_recall=0.0,
            priority_f1=0.0,
            location_accuracy=0.0,
            date_accuracy=0.0,
            reference_accuracy=0.0,
            avg_response_time_sec=0.0,
            total_processing_time_sec=total_processing_time_sec,
            department_confusion_matrix=empty_dept_cm,
            priority_confusion_matrix=empty_prio_cm,
            department_report={},
            priority_report={},
            api_errors=api_errors,
        )

    dept_acc = float(accuracy_score(y_true_dept, y_pred_dept))
    dept_prec, dept_rec, dept_f1, _ = precision_recall_fscore_support(
        y_true_dept,
        y_pred_dept,
        labels=DEPARTMENTS,
        average="macro",
        zero_division=0,
    )
    dept_cm = confusion_matrix(y_true_dept, y_pred_dept, labels=DEPARTMENTS).tolist()
    dept_rep = classification_report(
        y_true_dept,
        y_pred_dept,
        labels=DEPARTMENTS,
        output_dict=True,
        zero_division=0,
    )

    prio_acc = float(accuracy_score(y_true_prio, y_pred_prio))
    prio_prec, prio_rec, prio_f1, _ = precision_recall_fscore_support(
        y_true_prio,
        y_pred_prio,
        labels=PRIORITIES,
        average="macro",
        zero_division=0,
    )
    prio_cm = confusion_matrix(y_true_prio, y_pred_prio, labels=PRIORITIES).tolist()
    prio_rep = classification_report(
        y_true_prio,
        y_pred_prio,
        labels=PRIORITIES,
        output_dict=True,
        zero_division=0,
    )

    loc_acc = sum(loc_matches) / success_count
    date_acc = sum(date_matches) / success_count
    ref_acc = sum(ref_matches) / success_count
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    return StrategyEvaluationMetrics(
        strategy=strategy,
        strategy_label=label,
        total_records=total_records,
        successful_predictions=success_count,
        failed_api_requests=failed_count,
        valid_json_predictions=valid_json_count,
        department_accuracy=dept_acc,
        department_precision=float(dept_prec),
        department_recall=float(dept_rec),
        department_f1=float(dept_f1),
        priority_accuracy=prio_acc,
        priority_precision=float(prio_prec),
        priority_recall=float(prio_rec),
        priority_f1=float(prio_f1),
        location_accuracy=float(loc_acc),
        date_accuracy=float(date_acc),
        reference_accuracy=float(ref_acc),
        avg_response_time_sec=float(avg_latency),
        total_processing_time_sec=float(total_processing_time_sec),
        department_confusion_matrix=dept_cm,
        priority_confusion_matrix=prio_cm,
        department_report=dept_rep,
        priority_report=prio_rep,
        api_errors=api_errors,
    )


def build_comparison_dataframe(
    metrics_by_strategy: Dict[str, StrategyEvaluationMetrics],
) -> pd.DataFrame:
    """Create the side-by-side comparison table across Zero-Shot, Few-Shot, and CoT-Style."""
    rows = []
    metric_specs = [
        ("Department Accuracy", lambda m: f"{m.department_accuracy * 100:.2f}%"),
        ("Department Precision (Macro)", lambda m: f"{m.department_precision * 100:.2f}%"),
        ("Department Recall (Macro)", lambda m: f"{m.department_recall * 100:.2f}%"),
        ("Department F1-Score (Macro)", lambda m: f"{m.department_f1 * 100:.2f}%"),
        ("Priority Accuracy", lambda m: f"{m.priority_accuracy * 100:.2f}%"),
        ("Priority Precision (Macro)", lambda m: f"{m.priority_precision * 100:.2f}%"),
        ("Priority Recall (Macro)", lambda m: f"{m.priority_recall * 100:.2f}%"),
        ("Priority F1-Score (Macro)", lambda m: f"{m.priority_f1 * 100:.2f}%"),
        ("Location Extraction Accuracy", lambda m: f"{m.location_accuracy * 100:.2f}%"),
        ("Date Extraction Accuracy", lambda m: f"{m.date_accuracy * 100:.2f}%"),
        ("Reference Number Accuracy", lambda m: f"{m.reference_accuracy * 100:.2f}%"),
        ("Average Response Time (s)", lambda m: f"{m.avg_response_time_sec:.4f}s"),
        ("Total Processing Time (s)", lambda m: f"{m.total_processing_time_sec:.3f}s"),
        ("Successful Predictions", lambda m: f"{m.successful_predictions} / {m.total_records}"),
        ("Failed API Requests", lambda m: f"{m.failed_api_requests}"),
    ]
    for metric_name, formatter in metric_specs:
        row: Dict[str, str] = {"Metric": metric_name}
        for key in STRATEGY_KEYS:
            if key in metrics_by_strategy:
                row[STRATEGY_LABELS[key]] = formatter(metrics_by_strategy[key])
        rows.append(row)
    return pd.DataFrame(rows)


def run_evaluation(
    eval_df: pd.DataFrame,
    client: BaseLLMClient,
    *,
    strategies: Sequence[str] | None = None,
    random_seed: int = 42,
    results_dir: Path | str | None = None,
    prompts_dir: Path | str | None = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> EvaluationRunResult:
    """Evaluate all prompting strategies on the exact same evaluation dataframe."""
    chosen_strategies = list(strategies) if strategies is not None else list(STRATEGY_KEYS)
    classifier = ComplaintClassifier(client=client, prompts_dir=prompts_dir)
    eval_df = eval_df.reset_index(drop=True)

    total_calls = len(eval_df) * len(chosen_strategies)
    completed_calls = 0
    rate_limit_stopped = False

    strategy_metrics: Dict[str, StrategyEvaluationMetrics] = {}
    prediction_rows: List[Dict[str, Any]] = []

    for strategy in chosen_strategies:
        strat_results: List[ClassificationResult] = []
        strat_start = time.perf_counter()

        for row_idx in range(len(eval_df)):
            row = eval_df.iloc[row_idx]
            if rate_limit_stopped:
                res = ClassificationResult(
                    strategy=strategy,
                    strategy_label=STRATEGY_LABELS.get(strategy, strategy),
                    success=False,
                    is_demo=client.is_demo,
                    model_name=client.model_name,
                    latency_seconds=0.0,
                    error_type="rate_limit",
                    error_message="Skipped after prior Gemini API rate limit.",
                )
            else:
                res = classifier.classify(str(row["complaint_text"]), strategy=strategy)
                if not res.success and res.error_type == "rate_limit":
                    rate_limit_stopped = True

            strat_results.append(res)
            completed_calls += 1
            if progress_callback is not None:
                progress_callback(
                    completed_calls,
                    total_calls,
                    f"{STRATEGY_LABELS.get(strategy, strategy)} ({row_idx + 1}/{len(eval_df)})",
                )

            ext = res.extracted
            prediction_rows.append(
                {
                    "complaint_id": row["complaint_id"],
                    "strategy": strategy,
                    "strategy_label": STRATEGY_LABELS.get(strategy, strategy),
                    "mode": "Demo Mode (Simulated)" if res.is_demo else f"Live API ({res.model_name})",
                    "api_success": res.success,
                    "error_type": res.error_type or "",
                    "error_message": res.error_message or "",
                    "actual_department": row["actual_department"],
                    "predicted_department": ext.department if ext else "",
                    "actual_priority": row["actual_priority"],
                    "predicted_priority": ext.priority if ext else "",
                    "actual_location": row["actual_location"],
                    "predicted_location": ext.location if ext else "",
                    "actual_date": row["actual_date"],
                    "predicted_date": ext.complaint_date if ext else "",
                    "actual_reference_number": row["actual_reference_number"],
                    "predicted_reference_number": ext.reference_number if ext else "",
                    "valid_json": ext.is_valid_json if ext else False,
                    "latency_seconds": round(res.latency_seconds, 4),
                }
            )

        strat_elapsed = time.perf_counter() - strat_start
        strategy_metrics[strategy] = compute_strategy_metrics(
            strategy=strategy,
            records_df=eval_df,
            results=strat_results,
            total_processing_time_sec=strat_elapsed,
        )

    summary_df = build_comparison_dataframe(strategy_metrics)
    predictions_df = pd.DataFrame(prediction_rows)

    # Identify best strategy purely from measured results
    scored = [
        (key, m.composite_score())
        for key, m in strategy_metrics.items()
        if m.successful_predictions > 0
    ]
    if scored:
        best_key = max(scored, key=lambda item: item[1])[0]
        best_label = STRATEGY_LABELS.get(best_key, best_key)
    else:
        best_key = chosen_strategies[0]
        best_label = "No Successful Predictions"

    mode_label = "Demo Mode (Simulated)" if client.is_demo else f"Live Gemini API ({client.model_name})"
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    run_result = EvaluationRunResult(
        mode_label=mode_label,
        is_demo=client.is_demo,
        model_name=client.model_name,
        random_seed=random_seed,
        evaluated_count=len(eval_df),
        timestamp_utc=timestamp_utc,
        strategy_metrics=strategy_metrics,
        predictions_df=predictions_df,
        summary_df=summary_df,
        best_strategy_key=best_key,
        best_strategy_label=best_label,
        rate_limit_stopped=rate_limit_stopped,
    )

    if results_dir is not None:
        run_result.saved_files = save_evaluation_results(run_result, Path(results_dir))

    return run_result


def save_evaluation_results(run_result: EvaluationRunResult, results_dir: Path) -> Dict[str, str]:
    """Persist evaluation summary CSV, detailed predictions CSV, and JSON report."""
    results_dir.mkdir(parents=True, exist_ok=True)
    mode_slug = "demo" if run_result.is_demo else "live"

    summary_path = results_dir / f"evaluation_summary_{mode_slug}.csv"
    predictions_path = results_dir / f"evaluation_predictions_{mode_slug}.csv"
    report_path = results_dir / f"evaluation_report_{mode_slug}.json"

    run_result.summary_df.to_csv(summary_path, index=False)
    run_result.predictions_df.to_csv(predictions_path, index=False)

    report_payload = {
        "mode_label": run_result.mode_label,
        "is_demo": run_result.is_demo,
        "model_name": run_result.model_name,
        "random_seed": run_result.random_seed,
        "evaluated_count": run_result.evaluated_count,
        "timestamp_utc": run_result.timestamp_utc,
        "best_strategy_key": run_result.best_strategy_key,
        "best_strategy_label": run_result.best_strategy_label,
        "rate_limit_stopped": run_result.rate_limit_stopped,
        "metrics": {
            key: {
                "strategy_label": m.strategy_label,
                "total_records": m.total_records,
                "successful_predictions": m.successful_predictions,
                "failed_api_requests": m.failed_api_requests,
                "valid_json_predictions": m.valid_json_predictions,
                "department_accuracy": m.department_accuracy,
                "department_precision": m.department_precision,
                "department_recall": m.department_recall,
                "department_f1": m.department_f1,
                "priority_accuracy": m.priority_accuracy,
                "priority_precision": m.priority_precision,
                "priority_recall": m.priority_recall,
                "priority_f1": m.priority_f1,
                "location_accuracy": m.location_accuracy,
                "date_accuracy": m.date_accuracy,
                "reference_accuracy": m.reference_accuracy,
                "avg_response_time_sec": m.avg_response_time_sec,
                "total_processing_time_sec": m.total_processing_time_sec,
                "department_confusion_matrix": m.department_confusion_matrix,
                "priority_confusion_matrix": m.priority_confusion_matrix,
                "department_report": m.department_report,
                "priority_report": m.priority_report,
                "api_errors": m.api_errors,
            }
            for key, m in run_result.strategy_metrics.items()
        },
    }
    report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    return {
        "summary_csv": str(summary_path),
        "predictions_csv": str(predictions_path),
        "report_json": str(report_path),
    }


__all__ = [
    "StrategyEvaluationMetrics",
    "EvaluationRunResult",
    "select_evaluation_split",
    "compute_strategy_metrics",
    "build_comparison_dataframe",
    "run_evaluation",
    "save_evaluation_results",
]
