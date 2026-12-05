"""Tests for the HTML/CSS/JS web frontend assets and Python HTTP API handlers."""

from __future__ import annotations

import io
import json
from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

import server


class _FakeSocket:
    """In-memory socket-like wrapper to test TriageHTTPHandler without OS ports."""

    def __init__(self, raw_request: bytes) -> None:
        self._in = io.BytesIO(raw_request)
        self._out = io.BytesIO()

    def makefile(self, mode: str, *args: Any, **kwargs: Any):
        if "r" in mode:
            return self._in
        return self._out

    def sendall(self, data: bytes) -> None:
        self._out.write(data)

    def raw_response(self) -> bytes:
        return self._out.getvalue()


def _dispatch_http(method: str, path: str, body: Dict[str, Any] | None = None) -> Tuple[int, bytes]:
    payload_bytes = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n"
    if body is not None:
        headers += f"Content-Type: application/json\r\nContent-Length: {len(payload_bytes)}\r\n"
    headers += "\r\n"

    sock = _FakeSocket(headers.encode("utf-8") + payload_bytes)
    server.TriageHTTPHandler(sock, ("127.0.0.1", 0), None)
    raw = sock.raw_response()
    head, _, resp_body = raw.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("utf-8")
    status_code = int(status_line.split()[1])
    return status_code, resp_body


def test_static_frontend_assets_served() -> None:
    for path, expected in [
        ("/", "Ambergate Municipal Complaint Triage Cell"),
        ("/styles.css", ".strategy-grid"),
        ("/app.js", "handleAnalyzeSubmit"),
    ]:
        status, body = _dispatch_http("GET", path)
        assert status == HTTPStatus.OK
        assert expected in body.decode("utf-8")


def test_path_traversal_blocked() -> None:
    status, _ = _dispatch_http("GET", "/../requirements.txt")
    assert status == HTTPStatus.FORBIDDEN


def _strict_json_loads(raw_bytes: bytes) -> Any:
    def _reject_nonstandard(val: str) -> None:
        raise ValueError(f"Non-standard JSON constant found: {val}")

    return json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_nonstandard)


def test_status_and_dataset_endpoints() -> None:
    status, body = _dispatch_http("GET", "/api/status")
    assert status == HTTPStatus.OK
    status_data = _strict_json_loads(body)
    assert len(status_data["departments"]) == 9
    assert len(status_data["strategies"]) == 3

    status, body = _dispatch_http("GET", "/api/dataset")
    assert status == HTTPStatus.OK
    ds = _strict_json_loads(body)
    assert ds["total_complaints"] == 162
    assert ds["num_departments"] == 9


def test_analyze_endpoint_and_empty_validation() -> None:
    status, body = _dispatch_http(
        "POST",
        "/api/analyze",
        body={
            "complaint_text": "Major water leakage near Sector 15, Navi Mumbai. Ref MC1023 on 4 December 2026.",
            "mode": "demo",
        },
    )
    assert status == HTTPStatus.OK
    payload = json.loads(body.decode("utf-8"))
    assert set(payload["results"].keys()) == {"zero_shot", "few_shot", "cot_style"}
    assert payload["results"]["few_shot"]["extracted"]["department"] == "Water Supply"
    assert payload["results"]["few_shot"]["extracted"]["reference_number"] == "MC1023"

    bad_status, bad_body = _dispatch_http(
        "POST",
        "/api/analyze",
        body={"complaint_text": "   ", "mode": "demo"},
    )
    assert bad_status == HTTPStatus.BAD_REQUEST
    assert "error" in json.loads(bad_body.decode("utf-8"))


def test_evaluate_and_download_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "RESULTS_DIR", tmp_path / "results")
    status, body = _dispatch_http(
        "POST",
        "/api/evaluate",
        body={
            "dataset_source": "sample",
            "random_seed": 42,
            "max_records": 6,
            "mode": "demo",
        },
    )
    assert status == HTTPStatus.OK
    payload = json.loads(body.decode("utf-8"))
    assert payload["evaluated_count"] == 6
    assert payload["is_demo"] is True
    assert set(payload["metrics"].keys()) == {"zero_shot", "few_shot", "cot_style"}

    dl_status, dl_body = _dispatch_http("GET", "/api/download?type=dataset")
    assert dl_status == HTTPStatus.OK
    assert "complaint_id,complaint_text" in dl_body.decode("utf-8")
