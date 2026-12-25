"""The CLI with a scripted LLM and the in-process claims system."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from claimguard import cli
from claimguard.config import Settings
from claimguard.llm.fake import FakeClient
from claimguard.schemas.handoffs import ReviewDecision
from tests.integration.llm_scripts import _review, _script

runner = CliRunner()


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "build_llm", lambda: FakeClient(_script(), cost_usd_per_call=0.01))


def test_run_with_decide_approves_and_writes(settings: Settings) -> None:
    result = runner.invoke(cli.app, ["run", "CLM-001", "--decide"])
    assert result.exit_code == 0, result.output
    assert "CLM-001" in result.output
    assert "completed (completed)" in result.output
    assert "1/1 match ground truth" in result.output


def test_needs_info_stays_parked_under_decide(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script(reviewer=_review(ReviewDecision.NEEDS_INFO))
    monkeypatch.setattr(cli, "build_llm", lambda: FakeClient(script))
    result = runner.invoke(cli.app, ["run", "CLM-001", "--decide"])
    assert result.exit_code == 0, result.output
    assert "awaiting_approval" in result.output


def test_batch_then_report() -> None:
    result = runner.invoke(cli.app, ["batch", "--category", "clean"])
    assert result.exit_code == 0, result.output
    assert "10/10 match ground truth" in result.output

    report = runner.invoke(cli.app, ["report"])
    assert report.exit_code == 0, report.output
    body = json.loads(report.output)
    assert body["accuracy"]["graded"] == 10
    assert body["cost"]["llm_calls"] == 30


def test_an_unknown_claim_is_a_usage_error() -> None:
    result = runner.invoke(cli.app, ["run", "CLM-999"])
    assert result.exit_code == 2


def test_export_openapi_writes_both_documents(tmp_path: Path) -> None:
    result = runner.invoke(cli.app, ["export-openapi", "--out-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    orchestrator = json.loads((tmp_path / "openapi-claimguard.json").read_text())
    assert "/claims/{claim_id}/approve" in orchestrator["paths"]
    assert (tmp_path / "openapi-claims-system.json").exists()
