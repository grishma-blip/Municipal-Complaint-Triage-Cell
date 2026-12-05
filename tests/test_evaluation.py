"""Unit tests for dataset validation and evaluation metric calculations."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.dataset_generator import DEPARTMENTS, PRIORITIES, generate_datasets
from src.evaluation import (
    compute_strategy_metrics,
    run_evaluation,
    select_evaluation_split,
)
from src.llm_client import BaseLLMClient, DemoLLMClient, LLMResponse


class _ControlledEvalClient(BaseLLMClient):
    """Deterministic stub client returning controlled JSON and optional API failures."""

    def __init__(self, fail_indices: set[int] | None = None) -> None:
        self.fail_indices = fail_indices or set()
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "controlled-test-model"

    @property
    def is_demo(self) -> bool:
        return False

    def generate(self, prompt: str, *, strategy: str = "zero_shot", complaint_text: str = "") -> LLMResponse:
        idx = self.calls
        self.calls += 1
        if idx in self.fail_indices:
            return LLMResponse(
                text="",
                success=False,
                error_type="api_error",
                error_message="Simulated transient API failure",
                latency_seconds=0.1,
                is_demo=False,
                model_name=self.model_name,
            )

        payload = {
            "department": "Water Supply",
            "priority": "High",
            "location": "Northgate Circle, Ward 4",
            "complaint_date": "2026-12-04",
            "reference_number": "AMC1001",
            "summary": "Water main burst.",
            "decision_explanation": "Urgent water leak.",
        }
        return LLMResponse(
            text=json.dumps(payload),
            success=True,
            latency_seconds=0.25,
            is_demo=False,
            model_name=self.model_name,
        )


def test_generated_dataset_meets_all_requirements(tmp_path: Path) -> None:
    full_csv, sample_csv, records = generate_datasets(tmp_path, seed=42)
    assert full_csv.exists()
    assert sample_csv.exists()
    assert len(records) >= 150

    df = pd.read_csv(full_csv, dtype=str).fillna("Not Provided")
    required_cols = {
        "complaint_id",
        "complaint_text",
        "actual_department",
        "actual_priority",
        "actual_location",
        "actual_date",
        "actual_reference_number",
    }
    assert required_cols.issubset(set(df.columns))
    assert df["complaint_text"].nunique() == len(df)
    assert set(df["actual_department"].unique()) == set(DEPARTMENTS)
    assert set(df["actual_priority"].unique()) == set(PRIORITIES)

    # Ensure balanced distribution across departments and priorities
    assert df["actual_department"].value_counts().min() == 18
    assert df["actual_priority"].value_counts().min() == 54

    # Ensure missing values exist in dataset
    assert (df["actual_location"] == "Not Provided").sum() > 0
    assert (df["actual_date"] == "Not Provided").sum() > 0
    assert (df["actual_reference_number"] == "Not Provided").sum() > 0

    # Ensure few-shot example IDs/locations do not leak into dataset
    assert not df["actual_reference_number"].str.contains("FS-90").any()
    for few_loc in ("Old Foundry Crossing", "Harbor Market Lane", "Oakwood Terrace"):
        assert not df["actual_location"].str.contains(few_loc).any()

    sample_df = pd.read_csv(sample_csv, dtype=str)
    assert len(sample_df) == 18
    assert set(sample_df["actual_department"].unique()) == set(DEPARTMENTS)


def test_reproducible_split_and_demo_evaluation(tmp_path: Path) -> None:
    full_csv, _, _ = generate_datasets(tmp_path / "dataset", seed=42)
    df = pd.read_csv(full_csv, dtype=str).fillna("Not Provided")

    split_a = select_evaluation_split(df, test_size=0.25, random_seed=42, max_records=12)
    split_b = select_evaluation_split(df, test_size=0.25, random_seed=42, max_records=12)
    assert split_a["complaint_id"].tolist() == split_b["complaint_id"].tolist()

    run_res = run_evaluation(
        eval_df=split_a,
        client=DemoLLMClient(),
        random_seed=42,
        results_dir=tmp_path / "results",
    )
    assert run_res.is_demo is True
    assert run_res.evaluated_count == 12
    assert set(run_res.strategy_metrics.keys()) == {"zero_shot", "few_shot", "cot_style"}
    assert len(run_res.predictions_df) == 36
    assert Path(run_res.saved_files["summary_csv"]).exists()
    assert Path(run_res.saved_files["predictions_csv"]).exists()
    assert Path(run_res.saved_files["report_json"]).exists()


def test_api_failures_excluded_from_classification_mistakes() -> None:
    eval_df = pd.DataFrame(
        [
            {
                "complaint_id": "CMP-001",
                "complaint_text": "Water pipe burst at Northgate Circle, Ward 4 on 4 December 2026 ref AMC1001.",
                "actual_department": "Water Supply",
                "actual_priority": "High",
                "actual_location": "Northgate Circle, Ward 4",
                "actual_date": "4 December 2026",
                "actual_reference_number": "AMC1001",
            },
            {
                "complaint_id": "CMP-002",
                "complaint_text": "Garbage pileup near Linden Square.",
                "actual_department": "Sanitation and Waste Management",
                "actual_priority": "Medium",
                "actual_location": "Linden Square",
                "actual_date": "Not Provided",
                "actual_reference_number": "Not Provided",
            },
        ]
    )
    # Fail the 2nd complaint (index 1); 1st complaint matches ground truth 100%
    client = _ControlledEvalClient(fail_indices={1})
    run_res = run_evaluation(eval_df=eval_df, client=client, strategies=["zero_shot"])
    metrics = run_res.strategy_metrics["zero_shot"]

    assert metrics.total_records == 2
    assert metrics.successful_predictions == 1
    assert metrics.failed_api_requests == 1
    # Because API failure on CMP-002 is NOT counted as a classification mistake:
    assert metrics.department_accuracy == 1.0
    assert metrics.priority_accuracy == 1.0
    assert metrics.location_accuracy == 1.0
    assert metrics.date_accuracy == 1.0
    assert metrics.reference_accuracy == 1.0
    assert len(metrics.api_errors) == 1
    assert metrics.api_errors[0]["complaint_id"] == "CMP-002"
