"""Tests for cadence CLI commands and FastAPI CADENCE Studio backend."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cadence.cli import main as cli_main
from cadence.studio.server import create_studio_app


def test_cli_doctor_validate_extract_and_takeover(capsys: pytest.CaptureFixture[str]) -> None:
    repo = Path(__file__).resolve().parents[1]
    human_p = str(repo / "examples" / "traces" / "human_session.json")
    coexec_p = str(repo / "examples" / "traces" / "coexec_handoff.json")

    assert cli_main(["doctor"]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["modules"]["status"] == "ok"
    assert doc_out["modules"]["pc_mbb_dim"] == 38
    assert doc_out["modules"]["rc_imh_dim"] == 44

    assert cli_main(["validate", human_p]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["valid"] is True

    assert cli_main(["extract", human_p]) == 0
    ext_out = json.loads(capsys.readouterr().out)
    assert len(ext_out["pc_mbb_features"]) == 38
    assert len(ext_out["rc_imh_features"]) == 44

    assert cli_main(["takeover", coexec_p]) == 0
    tk_out = json.loads(capsys.readouterr().out)
    assert "switch_unit_indices" in tk_out


def test_studio_fastapi_serves_white_ui_and_audit_endpoint() -> None:
    repo = Path(__file__).resolve().parents[1]
    human_payload = json.loads((repo / "examples" / "traces" / "human_session.json").read_text(encoding="utf-8"))

    app = create_studio_app()
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "CADENCE" in r_index.text

    r_audit = client.post("/api/audit", json=human_payload)
    assert r_audit.status_code == 200
    body = r_audit.json()
    assert "agent_probability" in body
    assert body["rc_imh_dim"] == 44
