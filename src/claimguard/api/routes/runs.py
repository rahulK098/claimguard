"""Run listing and detail, and the cost and accuracy reports."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from claimguard.api.deps import OrchestratorDep
from claimguard.api.schemas import RunDetail, RunView, StepView
from claimguard.graph.replay import ReplayResult
from claimguard.reports import AccuracyReport, CostReport, accuracy_report, cost_report
from claimguard.schemas.state import RunStatus

router = APIRouter(tags=["runs"])


@router.get("/runs", response_model=list[RunView])
async def list_runs(
    orchestrator: OrchestratorDep,
    claim_id: str | None = None,
    run_status: Annotated[RunStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    include_replays: bool = False,
) -> list[RunView]:
    """Runs, newest first. Replays are left out unless `include_replays=true`."""
    runs = orchestrator.runner.runs.list_runs(
        claim_id=claim_id, status=run_status, limit=limit, include_replays=include_replays
    )
    return [RunView.of(r) for r in runs]


@router.get("/runs/{run_id}", response_model=RunDetail)
async def get_run(run_id: str, orchestrator: OrchestratorDep) -> RunDetail:
    """One run, with every step from the audit log and what each step decided."""
    store = orchestrator.runner.runs
    record = store.get_run(run_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no run {run_id}")
    return RunDetail(
        **RunView.of(record).model_dump(),
        steps=[StepView.of(s) for s in store.get_steps(run_id)],
    )


@router.post("/runs/{run_id}/replay", response_model=ReplayResult)
async def replay_run(
    run_id: str,
    orchestrator: OrchestratorDep,
    from_step: Annotated[
        int,
        Query(
            ge=0,
            description="0 replays from the claim; N forks the source's checkpoint after "
            "its first N steps. Can't be past the human gate.",
        ),
    ] = 0,
) -> ReplayResult:
    """Re-run a recorded run from its recorded LLM responses and say whether it
    reached the same place by the same path. No LLM call leaves the machine."""
    return await orchestrator.runner.replay(run_id, from_step=from_step)


@router.get("/reports/cost", response_model=CostReport, tags=["reports"])
async def get_cost_report(orchestrator: OrchestratorDep) -> CostReport:
    """Spend across all runs, by provider. Unpriced calls are counted separately."""
    return cost_report(orchestrator.runner.conn)


@router.get("/reports/accuracy", response_model=AccuracyReport, tags=["reports"])
async def get_accuracy_report(orchestrator: OrchestratorDep) -> AccuracyReport:
    """The latest run per fixture claim graded against its ground truth."""
    return accuracy_report(orchestrator.runner.conn)
