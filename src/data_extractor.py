"""JSON parsing, validation, and normalization for extracted complaint triage outputs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from src.dataset_generator import DEPARTMENTS, PRIORITIES

MISSING_VALUE = "Not Provided"
INVALID_VALUE = "Invalid / Unexpected"

_MISSING_SENTINELS = {
    "",
    "n/a",
    "na",
    "none",
    "null",
    "nil",
    "not provided",
    "not mentioned",
    "not specified",
    "unknown",
    "unavailable",
    "missing",
    "-",
    "--",
}

_DEPT_LOOKUP: Dict[str, str] = {dept.lower(): dept for dept in DEPARTMENTS}
_PRIORITY_LOOKUP: Dict[str, str] = {prio.lower(): prio for prio in PRIORITIES}

_DATE_FORMATS: Tuple[str, ...] = (
    "%d %B %Y",
    "%d %b %Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%B %d %Y",
    "%b %d %Y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%m/%d/%Y",
    "%m-%d-%Y",
)


@dataclass
class ExtractedComplaint:
    """Validated structured output parsed from an LLM response."""

    department: str
    priority: str
    location: str
    complaint_date: str
    reference_number: str
    summary: str
    decision_explanation: str
    raw_department: str = ""
    raw_priority: str = ""
    is_valid_json: bool = True
    is_valid_department: bool = True
    is_valid_priority: bool = True
    validation_warnings: List[str] = field(default_factory=list)
    parse_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a plain dictionary matching the JSON output schema."""
        return {
            "department": self.department,
            "priority": self.priority,
            "location": self.location,
            "complaint_date": self.complaint_date,
            "reference_number": self.reference_number,
            "summary": self.summary,
            "decision_explanation": self.decision_explanation,
            "is_valid_json": self.is_valid_json,
            "is_valid_department": self.is_valid_department,
            "is_valid_priority": self.is_valid_priority,
            "validation_warnings": list(self.validation_warnings),
            "parse_error": self.parse_error,
        }


def _strip_code_fences(text: str) -> str:
    """Remove surrounding markdown code fences if present."""
    cleaned = text.strip()
    fence_match = re.match(
        r"^```(?:json)?\s*\n?(.*?)\n?```$",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def extract_json_payload(raw_text: str) -> Dict[str, Any]:
    """Parse a JSON object from raw LLM output, tolerating code fences or surrounding text.

    Raises:
        ValueError: If no valid JSON object can be extracted.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("LLM returned an empty response.")

    cleaned = _strip_code_fences(raw_text)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError("Parsed JSON is not a JSON object.")
    except json.JSONDecodeError:
        pass

    # Fallback: locate the outermost JSON object substring
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in LLM response: {exc}") from exc

    raise ValueError("No valid JSON object found in LLM response.")


def clean_optional_field(value: Any) -> str:
    """Normalize optional metadata fields, converting missing sentinels to 'Not Provided'."""
    if value is None:
        return MISSING_VALUE
    text = str(value).strip()
    if text.lower() in _MISSING_SENTINELS:
        return MISSING_VALUE
    return text


def validate_department(value: Any) -> Tuple[str, str, bool]:
    """Validate department against the 9 canonical municipal categories.

    Returns:
        (canonical_or_invalid_label, raw_text, is_valid)
    """
    raw_text = "" if value is None else str(value).strip()
    if not raw_text:
        return INVALID_VALUE, raw_text, False

    normalized = " ".join(raw_text.split()).lower()
    if normalized in _DEPT_LOOKUP:
        return _DEPT_LOOKUP[normalized], raw_text, True

    return INVALID_VALUE, raw_text, False


def validate_priority(value: Any) -> Tuple[str, str, bool]:
    """Validate priority against High, Medium, or Low.

    Returns:
        (canonical_or_invalid_label, raw_text, is_valid)
    """
    raw_text = "" if value is None else str(value).strip()
    if not raw_text:
        return INVALID_VALUE, raw_text, False

    normalized = raw_text.lower()
    if normalized in _PRIORITY_LOOKUP:
        return _PRIORITY_LOOKUP[normalized], raw_text, True

    return INVALID_VALUE, raw_text, False


def parse_and_validate_response(raw_text: str) -> ExtractedComplaint:
    """Parse raw LLM output and return a validated ExtractedComplaint object.

    Never raises on malformed JSON or unexpected values; instead sets error/warning flags.
    """
    try:
        payload = extract_json_payload(raw_text)
    except ValueError as exc:
        return ExtractedComplaint(
            department=INVALID_VALUE,
            priority=INVALID_VALUE,
            location=MISSING_VALUE,
            complaint_date=MISSING_VALUE,
            reference_number=MISSING_VALUE,
            summary="Unable to parse structured summary from LLM response.",
            decision_explanation="Model response could not be parsed as valid JSON.",
            is_valid_json=False,
            is_valid_department=False,
            is_valid_priority=False,
            validation_warnings=[str(exc)],
            parse_error=str(exc),
        )

    warnings: List[str] = []

    dept, raw_dept, dept_valid = validate_department(payload.get("department"))
    if not dept_valid:
        warnings.append(
            f"Unexpected department '{raw_dept or '<empty>'}' not in allowed 9 categories."
        )

    prio, raw_prio, prio_valid = validate_priority(payload.get("priority"))
    if not prio_valid:
        warnings.append(
            f"Unexpected priority '{raw_prio or '<empty>'}' not in High/Medium/Low."
        )

    location = clean_optional_field(payload.get("location"))
    complaint_date = clean_optional_field(payload.get("complaint_date"))
    reference_number = clean_optional_field(payload.get("reference_number"))

    summary_raw = payload.get("summary")
    summary = str(summary_raw).strip() if summary_raw is not None else ""
    if not summary:
        summary = "No summary provided."
        warnings.append("Missing 'summary' field in JSON output.")

    explanation_raw = payload.get("decision_explanation")
    decision_explanation = str(explanation_raw).strip() if explanation_raw is not None else ""
    if not decision_explanation:
        decision_explanation = "No decision explanation provided."

    return ExtractedComplaint(
        department=dept,
        priority=prio,
        location=location,
        complaint_date=complaint_date,
        reference_number=reference_number,
        summary=summary,
        decision_explanation=decision_explanation,
        raw_department=raw_dept,
        raw_priority=raw_prio,
        is_valid_json=True,
        is_valid_department=dept_valid,
        is_valid_priority=prio_valid,
        validation_warnings=warnings,
        parse_error=None,
    )


def normalize_location_for_eval(value: str) -> str:
    """Normalize location string for exact-match evaluation."""
    cleaned = clean_optional_field(value)
    if cleaned == MISSING_VALUE:
        return "not provided"
    text = re.sub(r"[^\w\s]", " ", cleaned.lower())
    return " ".join(text.split())


def normalize_date_for_eval(value: str) -> str:
    """Normalize diverse date formats to YYYY-MM-DD when parseable for fair evaluation."""
    cleaned = clean_optional_field(value)
    if cleaned == MISSING_VALUE:
        return "not provided"

    # Strip ordinal suffixes like 4th, 1st, 2nd, 3rd
    candidate = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", cleaned, flags=re.IGNORECASE).strip()
    for fmt in _DATE_FORMATS:
        try:
            dt = datetime.strptime(candidate, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue

    return " ".join(cleaned.lower().split())


def normalize_reference_for_eval(value: str) -> str:
    """Normalize reference number for evaluation while treating missing values consistently."""
    cleaned = clean_optional_field(value)
    if cleaned == MISSING_VALUE:
        return "not provided"
    stripped = re.sub(r"^#+", "", cleaned).strip()
    return " ".join(stripped.split()).upper()


__all__ = [
    "MISSING_VALUE",
    "INVALID_VALUE",
    "ExtractedComplaint",
    "extract_json_payload",
    "clean_optional_field",
    "validate_department",
    "validate_priority",
    "parse_and_validate_response",
    "normalize_location_for_eval",
    "normalize_date_for_eval",
    "normalize_reference_for_eval",
]
