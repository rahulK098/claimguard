"""Claim submission and the human gate."""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response, status

from claimguard.api.deps import OrchestratorDep, SettingsDep
from claimguard.api.schemas import (
    ApproveRequest,
    BatchRequest,
    ClaimView,
    RejectRequest,
    RunView,
    SubmitClaimRequest,
)
from claimguard.config import Settings
from claimguard.fixtures import load_all_fixtures, load_fixture_by_id
from claimguard.schemas.approval import ApprovalDecision, ApprovalRequest
from claimguard.schemas.claim import ClaimFixture, ClaimInput, ClaimOutcome
from claimguard.tracing.export import TraceDocument, export_trace

router = APIRouter(prefix="/claims", tags=["claims"])

Wait = Annotated[
    bool,
    Query(
        description="Hold the response until the run parks at the gate or ends, and return "
        "it then (200), instead of returning at once (202)."
    ),
]


def _fixture(settings: Settings, claim_id: str) -> ClaimFixture:
    try:
        return load_fixture_by_id(settings.fixtures_dir, claim_id)
    except FileNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no fixture {claim_id}") from exc


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=RunView)
async def submit_claim(
    body: SubmitClaimRequest,
    orchestrator: OrchestratorDep,
    settings: SettingsDep,
    response: Response,
    wait: Wait = False,
) -> RunView:
    """Start a run for one claim, in the background."""
    claim: ClaimInput
    ground_truth: ClaimOutcome | None = None
    if body.fixture_id is not None:
        fixture = _fixture(settings, body.fixture_id)
        claim = ClaimInput.from_fixture(fixture)
        ground_truth = fixture.ground_truth.expected_outcome
    else:
        assert body.claim is not None
        claim = body.claim
    run_id = orchestrator.submit(claim, ground_truth=ground_truth)
    if wait:
        response.status_code = status.HTTP_200_OK
        return RunView.of(await orchestrator.wait(run_id))
    record = orchestrator.runner.runs.get_run(run_id)
    assert record is not None
    return RunView.of(record)


@router.post("/batch", status_code=status.HTTP_202_ACCEPTED, response_model=list[RunView])
async def submit_batch(
    body: BatchRequest,
    orchestrator: OrchestratorDep,
    settings: SettingsDep,
    response: Response,
    wait: Wait = False,
) -> list[RunView]:
    """Start runs for several fixtures; they queue behind the concurrency cap."""
    if body.claim_ids is not None:
        fixtures = [_fixture(settings, cid) for cid in body.claim_ids]
    else:
        fixtures = [
            f
            for f in load_all_fixtures(settings.fixtures_dir)
            if body.category is None or f.category == body.category
        ]
    run_ids = [
        orchestrator.submit(
            ClaimInput.from_fixture(f), ground_truth=f.ground_truth.expected_outcome
        )
        for f in fixtures
    ]
    if wait:
        response.status_code = status.HTTP_200_OK
        records = await asyncio.gather(*(orchestrator.wait(r) for r in run_ids))
        return [RunView.of(r) for r in records]
    runs = orchestrator.runner.runs
    return [RunView.of(r) for r in (runs.get_run(i) for i in run_ids) if r is not None]


@router.get("/{claim_id}", response_model=ClaimView)
async def get_claim(claim_id: str, orchestrator: OrchestratorDep) -> ClaimView:
    """The claim's latest run, and whether a decision has been written for it."""
    latest = orchestrator.runner.runs.latest_run(claim_id)
    if latest is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no runs for claim {claim_id}")
    return ClaimView(
        claim_id=claim_id,
        latest_run=RunView.of(latest),
        decision_of_record=await orchestrator.decision_of_record(claim_id),
    )


@router.get("/{claim_id}/trace", response_model=TraceDocument)
async def get_trace(
    claim_id: str,
    orchestrator: OrchestratorDep,
    settings: SettingsDep,
    run_id: Annotated[str | None, Query(description="Defaults to the claim's latest run.")] = None,
) -> TraceDocument:
    """The whole run as one JSON document: steps, LLM calls, approvals, and the
    decision of record. Read from SQLite, so it works with Jaeger down."""
    runs = orchestrator.runner.runs
    record = runs.get_run(run_id) if run_id else runs.latest_run(claim_id)
    if record is None or record.claim_id != claim_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no run for claim {claim_id}")
    document = export_trace(
        orchestrator.runner.conn, record.run_id, jaeger_ui_url=settings.jaeger_ui_url
    )
    assert document is not None
    return document.model_copy(
        update={"decision_of_record": await orchestrator.decision_of_record(claim_id)}
    )


@router.post("/{claim_id}/approve", response_model=RunView)
async def approve(claim_id: str, body: ApproveRequest, orchestrator: OrchestratorDep) -> RunView:
    """A human approves: mints the approval token and resumes the run to writeback."""
    record = await orchestrator.decide(
        claim_id,
        ApprovalRequest(decision=ApprovalDecision.APPROVE, actor=body.actor),
        run_id=body.run_id,
        payout_usd=body.payout_usd,
    )
    return RunView.of(record)


@router.post("/{claim_id}/reject", response_model=RunView)
async def reject(claim_id: str, body: RejectRequest, orchestrator: OrchestratorDep) -> RunView:
    """A human rejects: mints the token and resumes the run, which writes a denial."""
    record = await orchestrator.decide(
        claim_id,
        ApprovalRequest(decision=ApprovalDecision.REJECT, actor=body.actor),
        run_id=body.run_id,
    )
    return RunView.of(record)
