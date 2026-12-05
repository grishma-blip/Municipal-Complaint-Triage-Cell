"""Prompt strategy loading and formatting for Ambergate Municipal Complaint Triage Cell."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from src.dataset_generator import DEPARTMENTS, PRIORITIES

STRATEGY_KEYS: List[str] = ["zero_shot", "few_shot", "cot_style"]

STRATEGY_LABELS: Dict[str, str] = {
    "zero_shot": "Zero-Shot",
    "few_shot": "Few-Shot",
    "cot_style": "CoT-Style",
}

STRATEGY_DESCRIPTIONS: Dict[str, str] = {
    "zero_shot": (
        "Provides role definition, department list, priority rubric, and JSON schema "
        "instructions with zero example complaints."
    ),
    "few_shot": (
        "Provides 6 representative labeled examples covering varied departments, "
        "priorities, and missing-field patterns (disjoint from the evaluation dataset)."
    ),
    "cot_style": (
        "Guides the model through a 7-step structured evaluation checklist before "
        "emitting the same JSON schema with concise decision evidence."
    ),
}

PROMPT_FILE_MAP: Dict[str, str] = {
    "zero_shot": "zero_shot.txt",
    "few_shot": "few_shot.txt",
    "cot_style": "cot_style.txt",
}


def get_default_prompts_dir() -> Path:
    """Return the default prompts directory path relative to the project root."""
    return Path(__file__).resolve().parent.parent / "prompts"


def load_prompt_template(strategy: str, prompts_dir: Path | str | None = None) -> str:
    """Load the raw prompt template text for a given strategy.

    Args:
        strategy: One of 'zero_shot', 'few_shot', or 'cot_style'.
        prompts_dir: Optional directory containing prompt template files.

    Raises:
        ValueError: If strategy is unknown or template file is empty.
        FileNotFoundError: If template file does not exist.
    """
    if strategy not in PROMPT_FILE_MAP:
        raise ValueError(
            f"Unknown prompt strategy '{strategy}'. Expected one of {STRATEGY_KEYS}."
        )

    base_dir = Path(prompts_dir) if prompts_dir is not None else get_default_prompts_dir()
    template_path = base_dir / PROMPT_FILE_MAP[strategy]
    if not template_path.exists():
        raise FileNotFoundError(f"Prompt template file not found: {template_path}")

    content = template_path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Prompt template file is empty: {template_path}")
    if "{complaint_text}" not in content:
        raise ValueError(
            f"Prompt template '{template_path.name}' must contain '{{complaint_text}}' placeholder."
        )
    return content


def build_prompt(
    strategy: str,
    complaint_text: str,
    prompts_dir: Path | str | None = None,
) -> str:
    """Format a prompt template with the sanitized citizen complaint text."""
    if not isinstance(complaint_text, str) or not complaint_text.strip():
        raise ValueError("Complaint text must be a non-empty string.")
    template = load_prompt_template(strategy, prompts_dir=prompts_dir)
    # Use replace rather than str.format so curly braces in citizen text or JSON examples never break formatting.
    return template.replace("{complaint_text}", complaint_text.strip())


def list_strategies() -> List[str]:
    """Return supported strategy keys in canonical order."""
    return list(STRATEGY_KEYS)


__all__ = [
    "DEPARTMENTS",
    "PRIORITIES",
    "STRATEGY_KEYS",
    "STRATEGY_LABELS",
    "STRATEGY_DESCRIPTIONS",
    "PROMPT_FILE_MAP",
    "get_default_prompts_dir",
    "load_prompt_template",
    "build_prompt",
    "list_strategies",
]
