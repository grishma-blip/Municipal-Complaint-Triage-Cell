"""Unit tests for JSON parsing, validation, missing field handling, and normalizers."""

from __future__ import annotations

from src.data_extractor import (
    INVALID_VALUE,
    MISSING_VALUE,
    clean_optional_field,
    normalize_date_for_eval,
    normalize_location_for_eval,
    normalize_reference_for_eval,
    parse_and_validate_response,
    validate_department,
    validate_priority,
)


def test_parse_valid_json_all_fields() -> None:
    raw = """
    {
      "department": "Water Supply",
      "priority": "High",
      "location": "Sector 15, Navi Mumbai",
      "complaint_date": "4 December 2026",
      "reference_number": "MC1023",
      "summary": "Major water leakage reported near Sector 15.",
      "decision_explanation": "Burst supply line poses immediate flooding hazard."
    }
    """
    parsed = parse_and_validate_response(raw)
    assert parsed.is_valid_json is True
    assert parsed.is_valid_department is True
    assert parsed.is_valid_priority is True
    assert parsed.department == "Water Supply"
    assert parsed.priority == "High"
    assert parsed.location == "Sector 15, Navi Mumbai"
    assert parsed.complaint_date == "4 December 2026"
    assert parsed.reference_number == "MC1023"
    assert parsed.validation_warnings == []


def test_parse_json_with_markdown_fence_and_missing_fields() -> None:
    raw = """```json
    {
      "department": "  sanitation and waste management ",
      "priority": "medium",
      "location": "",
      "complaint_date": null,
      "reference_number": "N/A",
      "summary": "Overflowing bins.",
      "decision_explanation": "Missed pickup causes moderate nuisance."
    }
    ```"""
    parsed = parse_and_validate_response(raw)
    assert parsed.is_valid_json is True
    assert parsed.department == "Sanitation and Waste Management"
    assert parsed.priority == "Medium"
    assert parsed.location == MISSING_VALUE
    assert parsed.complaint_date == MISSING_VALUE
    assert parsed.reference_number == MISSING_VALUE


def test_malformed_and_empty_llm_responses_do_not_crash() -> None:
    for bad in ["", "   ", "Not JSON at all", "{broken: json"]:
        parsed = parse_and_validate_response(bad)
        assert parsed.is_valid_json is False
        assert parsed.department == INVALID_VALUE
        assert parsed.priority == INVALID_VALUE
        assert parsed.parse_error is not None


def test_unexpected_department_and_priority_are_flagged() -> None:
    raw = """{
      "department": "Space Exploration",
      "priority": "Urgent-Critical",
      "location": "Main Street",
      "complaint_date": "2026-12-01",
      "reference_number": "REF-77",
      "summary": "Odd response.",
      "decision_explanation": "Test."
    }"""
    parsed = parse_and_validate_response(raw)
    assert parsed.is_valid_json is True
    assert parsed.is_valid_department is False
    assert parsed.is_valid_priority is False
    assert parsed.department == INVALID_VALUE
    assert parsed.priority == INVALID_VALUE
    assert parsed.raw_department == "Space Exploration"
    assert parsed.raw_priority == "Urgent-Critical"
    assert len(parsed.validation_warnings) == 2


def test_department_and_priority_validators() -> None:
    assert validate_department("Electricity") == ("Electricity", "Electricity", True)
    assert validate_department("street lighting") == ("Street Lighting", "street lighting", True)
    assert validate_department("Unknown Dept")[2] is False

    assert validate_priority("HIGH") == ("High", "HIGH", True)
    assert validate_priority("Low") == ("Low", "Low", True)
    assert validate_priority("Extreme")[2] is False


def test_optional_field_and_reference_preservation() -> None:
    assert clean_optional_field(None) == MISSING_VALUE
    assert clean_optional_field("none") == MISSING_VALUE
    assert clean_optional_field("Unknown") == MISSING_VALUE
    assert clean_optional_field("AMB-2026/09") == "AMB-2026/09"

    assert normalize_reference_for_eval("#mc1023") == "MC1023"
    assert normalize_reference_for_eval("Not Provided") == "not provided"


def test_date_and_location_normalization_for_eval() -> None:
    assert normalize_date_for_eval("4 December 2026") == "2026-12-04"
    assert normalize_date_for_eval("2026-12-04") == "2026-12-04"
    assert normalize_date_for_eval("Dec 4, 2026") == "2026-12-04"
    assert normalize_date_for_eval("04/12/2026") == "2026-12-04"
    assert normalize_date_for_eval("N/A") == "not provided"

    assert normalize_location_for_eval("Sector 15, Navi Mumbai.") == "sector 15 navi mumbai"
    assert normalize_location_for_eval("Not Provided") == "not provided"
