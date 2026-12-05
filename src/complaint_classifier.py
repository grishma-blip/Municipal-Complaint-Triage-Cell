"""Complaint classifier orchestrating prompt strategies, LLM calls, and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

from src.data_extractor import ExtractedComplaint, parse_and_validate_response
from src.llm_client import BaseLLMClient
from src.prompt_strategies import STRATEGY_KEYS, STRATEGY_LABELS, build_prompt


@dataclass
class ClassificationResult:
    """Complete result of running one prompt strategy on a single complaint."""

    strategy: str
    strategy_label: str
    success: bool
    is_demo: bool
    model_name: str
    latency_seconds: float
    extracted: Optional[ExtractedComplaint] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    raw_response: str = ""


class ComplaintClassifier:
    """Classifies citizen complaints using independent prompting strategies."""

    def __init__(
        self,
        client: BaseLLMClient,
        prompts_dir: Path | str | None = None,
    ) -> None:
        self.client = client
        self.prompts_dir = prompts_dir

    def classify(self, complaint_text: str, strategy: str = "zero_shot") -> ClassificationResult:
        """Classify a single complaint with one prompting strategy."""
        label = STRATEGY_LABELS.get(strategy, strategy)

        if not isinstance(complaint_text, str) or not complaint_text.strip():
            return ClassificationResult(
                strategy=strategy,
                strategy_label=label,
                success=False,
                is_demo=self.client.is_demo,
                model_name=self.client.model_name,
                latency_seconds=0.0,
                extracted=None,
                error_type="invalid_input",
                error_message="Complaint text is empty. Please enter a citizen complaint to analyze.",
            )

        try:
            prompt = build_prompt(
                strategy=strategy,
                complaint_text=complaint_text,
                prompts_dir=self.prompts_dir,
            )
        except (ValueError, FileNotFoundError) as exc:
            return ClassificationResult(
                strategy=strategy,
                strategy_label=label,
                success=False,
                is_demo=self.client.is_demo,
                model_name=self.client.model_name,
                latency_seconds=0.0,
                extracted=None,
                error_type="prompt_error",
                error_message=str(exc),
            )

        response = self.client.generate(
            prompt,
            strategy=strategy,
            complaint_text=complaint_text,
        )

        if not response.success:
            return ClassificationResult(
                strategy=strategy,
                strategy_label=label,
                success=False,
                is_demo=response.is_demo,
                model_name=response.model_name,
                latency_seconds=response.latency_seconds,
                extracted=None,
                error_type=response.error_type or "api_error",
                error_message=response.error_message or "Unknown LLM error.",
                raw_response=response.text,
            )

        extracted = parse_and_validate_response(response.text)
        return ClassificationResult(
            strategy=strategy,
            strategy_label=label,
            success=True,
            is_demo=response.is_demo,
            model_name=response.model_name,
            latency_seconds=response.latency_seconds,
            extracted=extracted,
            error_type=None,
            error_message=None,
            raw_response=response.text,
        )

    def compare_strategies(
        self,
        complaint_text: str,
        strategies: Sequence[str] | None = None,
    ) -> Dict[str, ClassificationResult]:
        """Run the same complaint independently across all selected prompting strategies."""
        chosen = list(strategies) if strategies is not None else list(STRATEGY_KEYS)
        results: Dict[str, ClassificationResult] = {}
        for strategy in chosen:
            results[strategy] = self.classify(complaint_text, strategy=strategy)
        return results


__all__ = ["ClassificationResult", "ComplaintClassifier"]
