"""The results folder: generated from the run database, and right about it."""

from __future__ import annotations

import csv
from pathlib import Path

from typer.testing import CliRunner

from claimguard import cli
from claimguard.config import Settings
from claimguard.fixtures import load_fixture_by_id
from claimguard.graph.runner import ClaimRunner
from claimguard.llm.fake import FakeClient
from claimguard.results import collect, write_results
from claimguard.schemas.claim import ClaimInput
from claimguard.schemas.handoffs import ReviewDecision
from claimguard.store.db import connect
from claimguard.tools.claims_system import ClaimsSystemClient
from tests.integration.llm_scripts import _extraction, _review, _script


async def _record(
    settings: Settings, claims: ClaimsSystemClient, claim_id: str, decision: ReviewDecision
) -> None:
    fixture = load_fixture_by_id(settings.fixtures_dir, claim_id)
    extraction = _extraction(
        claim_id=claim_id,
        policy_number=fixture.policy.policy_number,
        claimant_id=fixture.claimant.claimant_id,
    )
    llm = FakeClient(
        _script(extractor=extraction, reviewer=_review(decision)), cost_usd_per_call=0.001
    )
    async with ClaimRunner(settings, llm=llm, claims=claims) as runner:
        await runner.start(
            ClaimInput.from_fixture(fixture), ground_truth=fixture.ground_truth.expected_outcome
        )


async def _three_runs(settings: Settings, claims: ClaimsSystemClient) -> None:
    await _record(settings, claims, "CLM-001", ReviewDecision.APPROVE)  # right
    await _record(
        settings, claims, "CLM-011", ReviewDecision.APPROVE
    )  # right only as first labeled
    await _record(settings, claims, "CLM-021", ReviewDecision.ESCALATE)  # right
    await _record(settings, claims, "CLM-001", ReviewDecision.DENY)  # a later, wrong run of CLM-001


async def test_the_results_folder(
    settings: Settings, claims_system_client: ClaimsSystemClient, tmp_path: Path
) -> None:
    await _three_runs(settings, claims_system_client)
    conn = connect(settings.db_path)
    try:
        results = collect(conn, settings.fixtures_dir, budget_usd=settings.budget_usd)
    finally:
        conn.close()
    out = tmp_path / "results"
    written = write_results(results, out)

    assert sorted(p.name for p in written) == [
        "accuracy.md", "cost_chart.png", "cost_report.md", "runs.csv",
    ]  # fmt: skip
    assert (out / "cost_chart.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Every run is in the CSV; only the latest run of each claim is graded.
    with (out / "runs.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    graded = {r["claim_id"]: r for r in rows if r["graded"] == "true"}
    assert set(graded) == {"CLM-001", "CLM-011", "CLM-021"}
    assert graded["CLM-001"]["recommendation"] == "deny"
    assert graded["CLM-021"]["recommendation"] == "needs_manual_review"
    assert graded["CLM-021"]["terminal_reason"] == "escalated"

    # Graded against the labels in force, and against the labels as first written.
    accuracy = (out / "accuracy.md").read_text(encoding="utf-8")
    assert "**Eval set: 1/3 correct (33%).**" in accuracy
    assert "from these same runs, is **2/3**" in accuracy
    assert "| CLM-011 | approve | needs_info |" in accuracy

    cost = (out / "cost_report.md").read_text(encoding="utf-8")
    assert "**3 claims, $0.0090 in total**" in cost
    assert "## Runs a guard stopped" in cost and "None." in cost  # escalation isn't a guard


async def test_the_cli_writes_the_folder(
    settings: Settings, claims_system_client: ClaimsSystemClient, tmp_path: Path,
) -> None:  # fmt: skip
    await _three_runs(settings, claims_system_client)
    out = tmp_path / "results"
    result = CliRunner().invoke(
        cli.app, ["report", "--db", str(settings.db_path), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "eval set: 1/3 correct" in result.output
    assert (out / "accuracy.md").exists()
