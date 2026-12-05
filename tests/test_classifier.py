"""Unit tests for prompt strategies, classifier orchestration, and edge cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.complaint_classifier import ComplaintClassifier
from src.llm_client import BaseLLMClient, DemoLLMClient, GeminiLLMClient, LLMResponse
from src.prompt_strategies import (
    STRATEGY_KEYS,
    build_prompt,
    load_prompt_template,
)


class _StubErrorClient(BaseLLMClient):
    """Stub client simulating API errors (e.g., rate limit or timeout)."""

    def __init__(self, error_type: str = "rate_limit", message: str = "Quota exceeded") -> None:
        self._error_type = error_type
        self._message = message

    @property
    def model_name(self) -> str:
        return "stub-model"

    @property
    def is_demo(self) -> bool:
        return False

    def generate(self, prompt: str, *, strategy: str = "zero_shot", complaint_text: str = "") -> LLMResponse:
        return LLMResponse(
            text="",
            success=False,
            error_type=self._error_type,
            error_message=self._message,
            latency_seconds=0.05,
            is_demo=False,
            model_name=self.model_name,
        )


def test_prompt_templates_load_and_stay_independent() -> None:
    zero = load_prompt_template("zero_shot")
    few = load_prompt_template("few_shot")
    cot = load_prompt_template("cot_style")

    # Zero-shot must not contain example complaints/outputs
    assert "Example 1" not in zero
    assert "FS-901" not in zero

    # Few-shot must contain >= 5 representative examples
    for idx in range(1, 7):
        assert f"Example {idx}:" in few
    assert "Not Provided" in few

    # CoT-style must specify structured steps without exposing hidden scratchpad
    assert "1. Understand the complaint" in cot
    assert "7. Return structured JSON" in cot

    for strategy in STRATEGY_KEYS:
        formatted = build_prompt(strategy, "Water pipe burst near Northgate Circle.")
        assert "Water pipe burst near Northgate Circle." in formatted


def test_unknown_strategy_raises_value_error() -> None:
    with pytest.raises(ValueError):
        load_prompt_template("unknown_strategy")


def test_classifier_handles_empty_and_short_complaints() -> None:
    classifier = ComplaintClassifier(client=DemoLLMClient())

    empty_res = classifier.classify("   ", strategy="zero_shot")
    assert empty_res.success is False
    assert empty_res.error_type == "invalid_input"

    short_res = classifier.classify("Water leak", strategy="few_shot")
    assert short_res.success is True
    assert short_res.is_demo is True
    assert short_res.extracted is not None
    assert short_res.extracted.department == "Water Supply"
    assert short_res.extracted.location == "Not Provided"
    assert short_res.extracted.complaint_date == "Not Provided"
    assert short_res.extracted.reference_number == "Not Provided"


def test_classifier_multi_issue_and_side_by_side_comparison() -> None:
    classifier = ComplaintClassifier(client=DemoLLMClient())
    text = (
        "Overflowing sewage manhole and dead streetlight near Northgate Circle, Ward 4. "
        "Reported on 4 December 2026, Ref #AMC1044."
    )
    results = classifier.compare_strategies(text)
    assert set(results.keys()) == {"zero_shot", "few_shot", "cot_style"}
    for key, res in results.items():
        assert res.success is True
        assert res.strategy == key
        assert res.extracted is not None
        assert res.extracted.reference_number == "AMC1044"
        assert res.extracted.complaint_date == "4 December 2026"
        assert "Northgate Circle" in res.extracted.location


def test_classifier_preserves_api_error_without_crashing() -> None:
    classifier = ComplaintClassifier(client=_StubErrorClient("rate_limit", "HTTP 429"))
    res = classifier.classify("Pothole on Main Road.", strategy="cot_style")
    assert res.success is False
    assert res.error_type == "rate_limit"
    assert "429" in (res.error_message or "")
    assert res.extracted is None


def test_gemini_client_without_key_returns_missing_api_key_error() -> None:
    client = GeminiLLMClient(api_key="", model="gemini-2.5-flash")
    resp = client.generate("test prompt")
    assert resp.success is False
    assert resp.error_type == "missing_api_key"
    assert resp.is_demo is False
