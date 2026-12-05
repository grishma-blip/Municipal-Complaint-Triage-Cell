"""Modular LLM client abstraction with Google Gemini API and Demo Mode fallback."""

from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_TIMEOUT_SECONDS = 30

_PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "replace_me", "none"}


@dataclass
class LLMResponse:
    """Standardized response returned by any LLM client implementation."""

    text: str
    success: bool
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    latency_seconds: float = 0.0
    is_demo: bool = False
    model_name: str = ""


class BaseLLMClient(ABC):
    """Abstract base class so additional LLM providers can be integrated cleanly."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the configured model identifier."""

    @property
    @abstractmethod
    def is_demo(self) -> bool:
        """Return True if this client produces simulated Demo Mode outputs."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        strategy: str = "zero_shot",
        complaint_text: str = "",
    ) -> LLMResponse:
        """Execute a prompt and return a standardized LLMResponse."""


def get_gemini_config() -> Dict[str, Any]:
    """Read Gemini configuration from environment variables without exposing secrets."""
    load_dotenv(override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    timeout_raw = os.getenv("LLM_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)).strip()
    try:
        timeout_seconds = max(5, int(timeout_raw))
    except ValueError:
        timeout_seconds = DEFAULT_TIMEOUT_SECONDS

    has_valid_key = api_key.lower() not in _PLACEHOLDER_KEYS
    return {
        "api_key": api_key if has_valid_key else "",
        "has_api_key": has_valid_key,
        "model": model,
        "timeout_seconds": timeout_seconds,
    }


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini API client using the official `google-genai` SDK."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> None:
        cfg = get_gemini_config()
        resolved_key = (api_key if api_key is not None else cfg["api_key"]).strip()
        self._api_key = "" if resolved_key.lower() in _PLACEHOLDER_KEYS else resolved_key
        self._model = (model or cfg["model"] or DEFAULT_GEMINI_MODEL).strip()
        self._timeout_seconds = timeout_seconds or cfg["timeout_seconds"]
        self._client = None

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_demo(self) -> bool:
        return False

    def _get_sdk_client(self):
        """Lazily construct and reuse the `google.genai.Client` instance."""
        if self._client is not None:
            return self._client
        from google import genai
        from google.genai import types

        self._client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(timeout=self._timeout_seconds * 1000),
        )
        return self._client

    def generate(
        self,
        prompt: str,
        *,
        strategy: str = "zero_shot",
        complaint_text: str = "",
    ) -> LLMResponse:
        """Send a prompt to the configured Gemini model and handle API failures safely."""
        if not self._api_key:
            return LLMResponse(
                text="",
                success=False,
                error_type="missing_api_key",
                error_message=(
                    "GEMINI_API_KEY is not configured. Add your key to .env or switch to Demo Mode."
                ),
                latency_seconds=0.0,
                is_demo=False,
                model_name=self._model,
            )

        start = time.perf_counter()
        try:
            from google.genai import errors, types

            client = self._get_sdk_client()
            config = types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            )
            response = client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=config,
            )
            latency = time.perf_counter() - start

            raw_text = getattr(response, "text", None) or ""
            if not raw_text.strip():
                return LLMResponse(
                    text="",
                    success=False,
                    error_type="empty_response",
                    error_message="Gemini API returned an empty response body.",
                    latency_seconds=latency,
                    is_demo=False,
                    model_name=self._model,
                )

            return LLMResponse(
                text=raw_text,
                success=True,
                latency_seconds=latency,
                is_demo=False,
                model_name=self._model,
            )

        except errors.APIError as exc:
            latency = time.perf_counter() - start
            code = getattr(exc, "code", None)
            msg = str(exc)
            lower_msg = msg.lower()
            if code == 429 or "resource_exhausted" in lower_msg or "quota" in lower_msg or "rate limit" in lower_msg:
                error_type = "rate_limit"
                friendly = (
                    "Gemini API rate limit or quota exceeded (HTTP 429). "
                    "Requests were paused to avoid repeated failures; you may retry later or use Demo Mode."
                )
            elif code in (401, 403) or "api key" in lower_msg or "permission" in lower_msg:
                error_type = "auth_error"
                friendly = f"Gemini API authentication failed (HTTP {code}): verify GEMINI_API_KEY."
            elif code in (408, 504) or "timeout" in lower_msg or "deadline" in lower_msg:
                error_type = "timeout"
                friendly = f"Gemini API request timed out after {self._timeout_seconds}s."
            else:
                error_type = "api_error"
                friendly = f"Gemini API error (HTTP {code or 'unknown'}): {msg}"

            return LLMResponse(
                text="",
                success=False,
                error_type=error_type,
                error_message=friendly,
                latency_seconds=latency,
                is_demo=False,
                model_name=self._model,
            )
        except TimeoutError:
            latency = time.perf_counter() - start
            return LLMResponse(
                text="",
                success=False,
                error_type="timeout",
                error_message=f"Request timed out after {self._timeout_seconds}s.",
                latency_seconds=latency,
                is_demo=False,
                model_name=self._model,
            )
        except Exception as exc:  # noqa: BLE001 - catch transport/SDK errors cleanly
            latency = time.perf_counter() - start
            lower_msg = str(exc).lower()
            err_type = "timeout" if "timeout" in lower_msg else "api_error"
            return LLMResponse(
                text="",
                success=False,
                error_type=err_type,
                error_message=f"Unexpected error calling Gemini API: {exc}",
                latency_seconds=latency,
                is_demo=False,
                model_name=self._model,
            )


class DemoLLMClient(BaseLLMClient):
    """Offline simulated client for Demo Mode when no Gemini API key is available.

    NOTE: Demo Mode outputs are generated locally using deterministic heuristics and
    MUST always be presented as simulated Demo Mode results, never as live Gemini API outputs.
    """

    _DEPT_KEYWORDS = [
        ("Drainage and Sewerage", ["sewer", "sewage", "drain", "drinage", "manhole", "culvert", "gully", "septic", "waterlogging", "stormwater", "storm grate"]),
        ("Water Supply", ["water main", "water supply", "watar", "tap water", "drinking water", "water pressure", "water leak", "water leakage", "water tanker", "water meter", "water tap", "water pipe", "pipeline", "water valve", "fountain valve"]),
        ("Street Lighting", ["streetlight", "streetlamp", "street light", "street lamp", "lamp post", "luminaire", "bollard light", "sodium lamp", "timer pillar", "led"]),
        ("Electricity", ["electric", "electricity", "power cable", "power line", "power cut", "power outage", "transformer", "voltage", "feeder pillar", "live wire", "bare copper", "short circuit", "meter cabinet", "phase failure"]),
        ("Sanitation and Waste Management", ["garbage", "garbge", "trash", "waste", "dumpster", "dustbin", "litter", "sweeping", "compost", "recycling bin", "compactor", "carcass", "slaughterhouse", "dump"]),
        ("Public Health", ["mosquito", "dengue", "cholera", "rabid", "stray dog", "pesticide", "rat", "rodent", "clinic", "vaccination", "flu", "hygiene", "food stall", "eatery", "vomiting", "diarrhea", "pigeon"]),
        ("Parks and Public Spaces", ["park", "swing", "slide", "gazebo", "walking track", "jogging track", "playground", "play area", "sprinkler", "bench", "flower bed", "amphitheater", "public ground", "oak tree"]),
        ("Roads and Infrastructure", ["pothole", "sinkhole", "road", "footpath", "pavement", "paver", "bridge", "guardrail", "flyover", "traffic", "speed breaker", "zebra crossing", "retaining wall", "excavation pit", "fallen tree", "curb", "resurfacing"]),
        ("Other / General Administration", ["tax", "certificate", "license", "portal", "helpdesk", "hotline", "ward office", "auditorium", "civic service", "website", "budget", "brochure", "noc", "shop registration", "facilitation", "grievance"]),
    ]

    _HIGH_CUES = [
        "burst", "flooding", "flooded", "sparking", "live wire", "live wires", "electrocution",
        "fire", "explosion", "collapsed", "collapse", "sinkhole", "biohazard", "toxic",
        "raw sewage", "gushing", "uncovered", "emergency", "urgent!!", "urgent", "bit three",
        "cholera", "vomiting", "dengue", "blackout", "snapped", "blocking both", "data breach",
        "shattered", "ambulance", "fire exit", "leaking from", "stung", "submerged", "unsafe",
    ]
    _LOW_CUES = [
        "requesting", "could you", "could the", "can someone", "can the", "asking", "inquiry",
        "clarify", "schedule", "timetable", "brochure", "checklist", "minor", "faded", "typo",
        "peeling paint", "repainting", "touch-up", "suggestion", "polite", "duplicate copy",
        "notice board", "routine", "non-urgent", "bird nest", "wobbles slightly", "dust buildup",
    ]

    def __init__(self, model: str = "demo-mode-simulated") -> None:
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_demo(self) -> bool:
        return True

    @staticmethod
    def _extract_reference(text: str) -> str:
        patterns = [
            r"(?:reference\s*(?:number|no\.?|id)?|complaint\s*(?:ref|no\.?)|ticket\s*(?:id|#)?|ref\s*(?:id|no\.?)?)\s*[:#]?\s*([A-Z]{2,5}[-/]?\d{2,6}(?:/\d{1,4})?)",
            r"#([A-Z]{2,5}[-/]?\d{2,6}(?:/\d{1,4})?)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                return match.group(1).strip().rstrip(".,;")
        return "Not Provided"

    @staticmethod
    def _extract_date(text: str) -> str:
        patterns = [
            r"\b\d{4}-\d{2}-\d{2}\b",
            r"\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b",
            r"\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b",
            r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                return match.group(0).strip()
        return "Not Provided"

    @staticmethod
    def _extract_location(text: str) -> str:
        # Match phrases like "near Sector 15, Navi Mumbai." or "at Northgate Circle, Ward 4"
        loc_pattern = (
            r"\b(?:near|at|in|around|for|outside|inside|along|behind)\s+"
            r"([A-Z][A-Za-z0-9\s,'#-]{3,55}?)"
            r"(?=\s+(?:since|after|because|has|have|is|are|was|were|and|that|for|due|which|when|causing|leaving|making|threatening)\b|[.;!?]|$)"
        )
        for match in re.finditer(loc_pattern, text):
            candidate = match.group(1).strip(" ,.")
            lowered = candidate.lower()
            if any(skip in lowered for skip in ("monday", "tuesday", "jan", "feb", "december", "october", "november", "our area", "our lane", "our street", "our locality")):
                continue
            if len(candidate) >= 4:
                return candidate
        return "Not Provided"

    def generate(
        self,
        prompt: str,
        *,
        strategy: str = "zero_shot",
        complaint_text: str = "",
    ) -> LLMResponse:
        """Produce a deterministic simulated JSON response for Demo Mode."""
        start = time.perf_counter()
        source_text = complaint_text.strip()
        if not source_text:
            # Fallback if only prompt was provided
            source_text = prompt.split("### Citizen Complaint")[-1].strip()

        lowered = source_text.lower()

        department = "Other / General Administration"
        for dept, keywords in self._DEPT_KEYWORDS:
            if any(kw in lowered for kw in keywords):
                department = dept
                break

        if any(cue in lowered for cue in self._HIGH_CUES):
            priority = "High"
        elif any(cue in lowered for cue in self._LOW_CUES):
            priority = "Low"
        else:
            priority = "Medium"

        # Simulate realistic slight sensitivity differences in Zero-Shot vs Few-Shot/CoT
        # so Demo Mode illustrates strategy comparison without fabricating static tables.
        if strategy == "zero_shot" and "water" in lowered and "drain" in lowered and "sewer" not in lowered:
            department = "Water Supply"
        if strategy == "zero_shot" and priority == "Low" and "broken" in lowered:
            priority = "Medium"

        location = self._extract_location(source_text)
        complaint_date = self._extract_date(source_text)
        reference_number = self._extract_reference(source_text)

        first_sentence = source_text.split(".")[0].strip()
        summary = (first_sentence[:137] + "...") if len(first_sentence) > 140 else first_sentence
        if summary and not summary.endswith("."):
            summary += "."

        if strategy == "cot_style":
            explanation = (
                f"[Demo Mode - CoT-Style] Identified core issue under {department}; "
                f"assessed public impact as {priority} urgency based on severity cues."
            )
        elif strategy == "few_shot":
            explanation = (
                f"[Demo Mode - Few-Shot] Matched pattern to {department} with {priority} priority "
                f"and structured field extraction."
            )
        else:
            explanation = (
                f"[Demo Mode - Zero-Shot] Classified under {department} at {priority} priority "
                f"from complaint context."
            )

        payload = {
            "department": department,
            "priority": priority,
            "location": location,
            "complaint_date": complaint_date,
            "reference_number": reference_number,
            "summary": summary or "Citizen complaint logged for municipal review.",
            "decision_explanation": explanation,
        }
        latency = time.perf_counter() - start
        return LLMResponse(
            text=json.dumps(payload),
            success=True,
            latency_seconds=latency,
            is_demo=True,
            model_name=self._model,
        )


def create_llm_client(prefer_live: bool = True, model: Optional[str] = None) -> BaseLLMClient:
    """Factory returning GeminiLLMClient when configured and requested, else DemoLLMClient."""
    cfg = get_gemini_config()
    if prefer_live and cfg["has_api_key"]:
        return GeminiLLMClient(
            api_key=cfg["api_key"],
            model=model or cfg["model"],
            timeout_seconds=cfg["timeout_seconds"],
        )
    return DemoLLMClient()


__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_TIMEOUT_SECONDS",
    "LLMResponse",
    "BaseLLMClient",
    "GeminiLLMClient",
    "DemoLLMClient",
    "get_gemini_config",
    "create_llm_client",
]
