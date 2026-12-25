"""The orchestrator's run manager: background runs, a concurrency cap, the gate.

Runs execute as asyncio tasks in the API process (ADR-0014). A semaphore caps
how many run at once, so a batch submission queues instead of tripping a
provider's rate limit. Each run has its own lock, so two concurrent decisions
on one parked run cannot both resume it.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict

from claimguard.graph.runner import ClaimRunner, RunNotAwaitingApprovalError, RunNotFoundError
from claimguard.schemas.approval import ApprovalDecision, ApprovalRequest
from claimguard.schemas.claim import ClaimInput, ClaimOutcome
from claimguard.schemas.state import RunStatus
from claimguard.store.runs import RunRecord
from claimguard.tools.claims_system import ClaimsSystemClient, NotFoundError

log = logging.getLogger(__name__)


class ClaimAlreadyDecidedError(RuntimeError):
    """The claims system already holds a decision for this claim.

    It accepts one decision of record per claim, so a second approval or
    rejection is refused here, before any token is minted.
    """


class Orchestrator:
    def __init__(
        self, runner: ClaimRunner, claims: ClaimsSystemClient, *, max_concurrent_runs: int
    ) -> None:
        self.runner = runner
        self._claims = claims
        self._slots = asyncio.Semaphore(max_concurrent_runs)
        self._tasks: dict[str, asyncio.Task[RunRecord]] = {}
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    def recover_interrupted_runs(self) -> list[str]:
        """End runs a previous process left mid-flight.

        A run parked at the gate is safe across a restart (it is checkpointed
        and waits for a human). A run that was *executing* when the process
        stopped has no task driving it any more; without this it would show
        ``running`` forever.
        """
        stale = self.runner.runs.list_runs(status=RunStatus.RUNNING, limit=10_000)
        for run in stale:
            self.runner.runs.mark_error(
                run.run_id, "interrupted: the orchestrator stopped while this run was executing"
            )
        return [r.run_id for r in stale]

    def submit(self, claim: ClaimInput, *, ground_truth: ClaimOutcome | None = None) -> str:
        """Register a run and start it in the background; returns its id at once."""
        run_id = self.runner.create(claim, ground_truth=ground_truth)
        task = asyncio.create_task(self._execute(run_id, claim), name=run_id)
        self._tasks[run_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(run_id, None))
        return run_id

    async def _execute(self, run_id: str, claim: ClaimInput) -> RunRecord:
        async with self._slots, self._locks[run_id]:
            return await self.runner.execute(run_id, claim)

    async def wait(self, run_id: str) -> RunRecord:
        """Wait for a background run to park or end; returns its row."""
        task = self._tasks.get(run_id)
        if task is not None:
            await asyncio.shield(task)
        record = self.runner.runs.get_run(run_id)
        if record is None:
            raise RunNotFoundError(run_id)
        return record

    async def decide(
        self,
        claim_id: str,
        request: ApprovalRequest,
        *,
        run_id: str | None = None,
        payout_usd: float | None = None,
    ) -> RunRecord:
        """A human's approve or reject, for a named run or the claim's latest parked one."""
        record = self._resolve_parked(claim_id, run_id)
        async with self._locks[record.run_id]:
            await self._require_undecided(claim_id)
            return await self.runner.decide(
                record.run_id,
                request,
                payout_usd=payout_usd if request.decision == ApprovalDecision.APPROVE else None,
            )

    def _resolve_parked(self, claim_id: str, run_id: str | None) -> RunRecord:
        if run_id is None:
            record = self.runner.runs.latest_run(claim_id, status=RunStatus.AWAITING_APPROVAL)
            if record is None:
                raise RunNotAwaitingApprovalError(f"claim {claim_id} has no run awaiting approval")
            return record
        record = self.runner.runs.get_run(run_id)
        if record is None or record.claim_id != claim_id:
            raise RunNotFoundError(f"no run {run_id} for claim {claim_id}")
        return record

    async def _require_undecided(self, claim_id: str) -> None:
        try:
            status = await self._claims.get_decision_status(claim_id)
        except NotFoundError:
            return  # unknown to the claims system; its own write will say so
        decision = status.get("decision")
        if isinstance(decision, dict):
            raise ClaimAlreadyDecidedError(
                f"claim {claim_id} already has a decision of record "
                f"({decision.get('decision')} by run {decision.get('run_id')})"
            )

    async def decision_of_record(self, claim_id: str) -> dict[str, object] | None:
        try:
            status = await self._claims.get_decision_status(claim_id)
        except NotFoundError:
            return None
        decision = status.get("decision")
        return decision if isinstance(decision, dict) else None

    async def shutdown(self) -> None:
        """Cancel runs still executing and mark them interrupted."""
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.recover_interrupted_runs()
