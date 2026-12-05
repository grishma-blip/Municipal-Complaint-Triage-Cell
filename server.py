"""Lightweight Python HTTP + JSON API server for the HTML/CSS/JS frontend.

Serves static files from `web/` and connects browser fetch() calls directly to the
`src/` AI complaint classification and prompt evaluation backend.
"""

from __future__ import annotations

import json
import mimetypes
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

import pandas as pd

from src.complaint_classifier import ComplaintClassifier
from src.dataset_generator import DEPARTMENTS, PRIORITIES, generate_datasets
from src.evaluation import EvaluationRunResult, run_evaluation, select_evaluation_split
from src.llm_client import DemoLLMClient, GeminiLLMClient, get_gemini_config
from src.prompt_strategies import STRATEGY_DESCRIPTIONS, STRATEGY_KEYS, STRATEGY_LABELS

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"
DATASET_PATH = PROJECT_ROOT / "dataset" / "complaints.csv"
SAMPLE_DATASET_PATH = PROJECT_ROOT / "dataset" / "sample_complaints.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
PROMPTS_DIR = PROJECT_ROOT / "prompts"


def _ensure_datasets() -> None:
    if not DATASET_PATH.exists() or not SAMPLE_DATASET_PATH.exists():
        generate_datasets(DATASET_PATH.parent)


def _load_csv_records(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str).fillna("Not Provided")


def _serialize_eval_result(run_res: EvaluationRunResult) -> Dict[str, Any]:
    """Convert EvaluationRunResult into a JSON-friendly payload for the web UI."""
    return {
        "mode_label": run_res.mode_label,
        "is_demo": run_res.is_demo,
        "model_name": run_res.model_name,
        "random_seed": run_res.random_seed,
        "evaluated_count": run_res.evaluated_count,
        "timestamp_utc": run_res.timestamp_utc,
        "best_strategy_key": run_res.best_strategy_key,
        "best_strategy_label": run_res.best_strategy_label,
        "rate_limit_stopped": run_res.rate_limit_stopped,
        "summary_rows": run_res.summary_df.to_dict(orient="records"),
        "predictions": run_res.predictions_df.fillna("").to_dict(orient="records"),
        "metrics": {
            key: {
                "strategy": key,
                "strategy_label": m.strategy_label,
                "total_records": m.total_records,
                "successful_predictions": m.successful_predictions,
                "failed_api_requests": m.failed_api_requests,
                "valid_json_predictions": m.valid_json_predictions,
                "department_accuracy": round(m.department_accuracy, 4),
                "department_precision": round(m.department_precision, 4),
                "department_recall": round(m.department_recall, 4),
                "department_f1": round(m.department_f1, 4),
                "priority_accuracy": round(m.priority_accuracy, 4),
                "priority_precision": round(m.priority_precision, 4),
                "priority_recall": round(m.priority_recall, 4),
                "priority_f1": round(m.priority_f1, 4),
                "location_accuracy": round(m.location_accuracy, 4),
                "date_accuracy": round(m.date_accuracy, 4),
                "reference_accuracy": round(m.reference_accuracy, 4),
                "avg_response_time_sec": round(m.avg_response_time_sec, 4),
                "total_processing_time_sec": round(m.total_processing_time_sec, 4),
                "department_confusion_matrix": m.department_confusion_matrix,
                "priority_confusion_matrix": m.priority_confusion_matrix,
                "department_report": m.department_report,
                "priority_report": m.priority_report,
                "api_errors": m.api_errors,
            }
            for key, m in run_res.strategy_metrics.items()
        },
    }


def _load_saved_eval_json(mode_slug: str) -> Optional[Dict[str, Any]]:
    """Read previously saved evaluation report + CSVs from results/ if available."""
    report_path = RESULTS_DIR / f"evaluation_report_{mode_slug}.json"
    summary_path = RESULTS_DIR / f"evaluation_summary_{mode_slug}.csv"
    predictions_path = RESULTS_DIR / f"evaluation_predictions_{mode_slug}.csv"
    if not (report_path.exists() and summary_path.exists() and predictions_path.exists()):
        return None
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        summary_df = pd.read_csv(summary_path, keep_default_na=False)
        report["summary_rows"] = summary_df.to_dict(orient="records")
        preds_df = pd.read_csv(predictions_path, keep_default_na=False)
        report["predictions"] = preds_df.astype(object).where(preds_df.notna(), "").to_dict(orient="records")
        return report
    except Exception:  # noqa: BLE001
        return None


def build_status_payload() -> Dict[str, Any]:
    """Return environment status, strategy metadata, and any saved evaluation report."""
    cfg = get_gemini_config()
    mode_slug = "live" if cfg["has_api_key"] else "demo"
    saved_eval = _load_saved_eval_json(mode_slug) or _load_saved_eval_json("demo")
    return {
        "has_api_key": cfg["has_api_key"],
        "default_model": cfg["model"],
        "available_models": list(
            dict.fromkeys([cfg["model"], "gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"])
        ),
        "departments": DEPARTMENTS,
        "priorities": PRIORITIES,
        "strategies": [
            {
                "key": key,
                "label": STRATEGY_LABELS[key],
                "description": STRATEGY_DESCRIPTIONS[key],
            }
            for key in STRATEGY_KEYS
        ],
        "saved_evaluation": saved_eval,
    }


def build_dataset_payload() -> Dict[str, Any]:
    """Return full synthetic dataset rows and computed summary distributions."""
    _ensure_datasets()
    df = _load_csv_records(DATASET_PATH)
    sample_df = _load_csv_records(SAMPLE_DATASET_PATH)

    dept_counts = {
        dept: int((df["actual_department"] == dept).sum()) for dept in DEPARTMENTS
    }
    prio_counts = {
        prio: int((df["actual_priority"] == prio).sum()) for prio in PRIORITIES
    }
    dept_prio_matrix = {
        dept: {
            prio: int(
                ((df["actual_department"] == dept) & (df["actual_priority"] == prio)).sum()
            )
            for prio in PRIORITIES
        }
        for dept in DEPARTMENTS
    }
    return {
        "total_complaints": len(df),
        "sample_complaints_count": len(sample_df),
        "num_departments": len(DEPARTMENTS),
        "department_counts": dept_counts,
        "priority_counts": prio_counts,
        "department_priority_breakdown": dept_prio_matrix,
        "missing_counts": {
            "location": int((df["actual_location"] == "Not Provided").sum()),
            "date": int((df["actual_date"] == "Not Provided").sum()),
            "reference_number": int((df["actual_reference_number"] == "Not Provided").sum()),
        },
        "records": df.to_dict(orient="records"),
    }


def handle_analyze_request(body: Dict[str, Any]) -> Dict[str, Any]:
    """Classify one complaint across Zero-Shot, Few-Shot, and CoT-Style."""
    complaint_text = str(body.get("complaint_text", ""))
    requested_mode = str(body.get("mode", "auto")).lower()
    model_name = str(body.get("model") or "").strip() or None

    cfg = get_gemini_config()
    use_demo = requested_mode == "demo" or not cfg["has_api_key"]
    client = DemoLLMClient() if use_demo else GeminiLLMClient(model=model_name or cfg["model"])

    classifier = ComplaintClassifier(client=client, prompts_dir=PROMPTS_DIR)
    results = classifier.compare_strategies(complaint_text)

    serialized: Dict[str, Any] = {}
    for key, res in results.items():
        serialized[key] = {
            "strategy": res.strategy,
            "strategy_label": res.strategy_label,
            "success": res.success,
            "is_demo": res.is_demo,
            "model_name": res.model_name,
            "latency_seconds": round(res.latency_seconds, 4),
            "error_type": res.error_type,
            "error_message": res.error_message,
            "raw_response": res.raw_response,
            "extracted": res.extracted.to_dict() if res.extracted else None,
        }

    return {
        "is_demo": client.is_demo,
        "model_name": client.model_name,
        "results": serialized,
    }


def handle_evaluate_request(body: Dict[str, Any]) -> Dict[str, Any]:
    """Run 3-strategy evaluation on the selected split and persist CSV/JSON reports."""
    _ensure_datasets()
    dataset_source = str(body.get("dataset_source", "full"))
    test_size = float(body.get("test_size", 0.25))
    random_seed = int(body.get("random_seed", 42))
    max_records_raw = int(body.get("max_records", 0))
    max_records = max_records_raw if max_records_raw > 0 else None

    requested_mode = str(body.get("mode", "auto")).lower()
    model_name = str(body.get("model") or "").strip() or None
    cfg = get_gemini_config()
    use_demo = requested_mode == "demo" or not cfg["has_api_key"]
    client = DemoLLMClient() if use_demo else GeminiLLMClient(model=model_name or cfg["model"])

    source_df = _load_csv_records(SAMPLE_DATASET_PATH if dataset_source == "sample" else DATASET_PATH)
    effective_test_size = 1.0 if dataset_source == "sample" else min(max(test_size, 0.1), 1.0)
    eval_df = select_evaluation_split(
        source_df,
        test_size=effective_test_size,
        random_seed=random_seed,
        max_records=max_records,
    )

    run_res = run_evaluation(
        eval_df=eval_df,
        client=client,
        random_seed=random_seed,
        results_dir=RESULTS_DIR,
        prompts_dir=PROMPTS_DIR,
    )
    return _serialize_eval_result(run_res)


class TriageHTTPHandler(BaseHTTPRequestHandler):
    """Serves static HTML/CSS/JS assets and JSON API endpoints."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep terminal output clean during tests and normal runs
        pass

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, file_path: Path, download_name: Optional[str] = None) -> None:
        if not file_path.exists() or not file_path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found."})
            return
        content = file_path.read_bytes()
        mime_type, _ = mimetypes.guess_type(str(file_path))
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime_type or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(content)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path

        if route == "/api/status":
            self._send_json(HTTPStatus.OK, build_status_payload())
            return

        if route == "/api/dataset":
            self._send_json(HTTPStatus.OK, build_dataset_payload())
            return

        if route == "/api/download":
            params = parse_qs(parsed.query)
            kind = (params.get("type") or ["dataset"])[0]
            mode_slug = "live" if (params.get("mode") or ["demo"])[0] == "live" else "demo"
            if kind == "dataset":
                self._send_file(DATASET_PATH, download_name="ambergate_complaints.csv")
            elif kind == "summary":
                self._send_file(
                    RESULTS_DIR / f"evaluation_summary_{mode_slug}.csv",
                    download_name=f"evaluation_summary_{mode_slug}.csv",
                )
            elif kind == "predictions":
                self._send_file(
                    RESULTS_DIR / f"evaluation_predictions_{mode_slug}.csv",
                    download_name=f"evaluation_predictions_{mode_slug}.csv",
                )
            else:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid download type."})
            return

        # Serve static frontend files from web/ safely
        rel = "index.html" if route == "/" else route.lstrip("/")
        target = (WEB_DIR / rel).resolve()
        if WEB_DIR.resolve() not in target.parents and target != WEB_DIR.resolve():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden path."})
            return
        self._send_file(target)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            body = self._read_json_body()
        except json.JSONDecodeError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON request body."})
            return

        if parsed.path == "/api/analyze":
            text = str(body.get("complaint_text", ""))
            if not text.strip():
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Please enter a citizen complaint before analyzing."},
                )
                return
            self._send_json(HTTPStatus.OK, handle_analyze_request(body))
            return

        if parsed.path == "/api/evaluate":
            self._send_json(HTTPStatus.OK, handle_evaluate_request(body))
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    _ensure_datasets()
    return ThreadingHTTPServer((host, port), TriageHTTPHandler)


def main() -> None:
    host = os.getenv("WEB_HOST", "127.0.0.1")
    port = int(os.getenv("WEB_PORT", "8000"))
    server = create_server(host=host, port=port)
    print(f"Ambergate Municipal Complaint Triage Cell running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
