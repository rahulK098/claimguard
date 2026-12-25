"""Start a claim run, park it at the human gate, resume it with a decision.

This is the whole lifecycle with no HTTP in the way; Phase 5's API is a thin
layer over ``ClaimRunner``. Each run is a LangGraph thread (``thread_id =
run_id``) checkpointed to SQLite after every step, so a run parked at the
gate survives a restart and resumes exactly where it stopped.
"""

from __future__ import annotations

import logging
import sqlite3
import uuid
from pathlib import Path
from types import TracebackType
from typing import Self

import aiosqlite
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from claimguard.config import Settings
from claimguard.graph.builder import ClaimGraph, build_graph
from claimguard.graph.guards import Limits
from claimguard.graph.nodes import Efforts, NodeDeps
from claimguard.graph.state import CHECKPOINT_TYPES, ClaimState, GateDecision
from claimguard.graph.supervisor import Node
from claimguard.llm.client import LLMClient
from claimguard.llm.recording import RecordingClient
from claimguard.schemas.approval import ApprovalDecision, ApprovalRequest, ApprovalToken
from claimguard.schemas.claim import ClaimInput, ClaimOutcome
from claimguard.schemas.handoffs import ReviewDecision
from claimguard.schemas.state import RunStatus
from claimguard.store.db import connect
from claimguard.store.runs import RunRecord, RunStore
from claimguard.store.steps import LlmCallStore
from claimguard.tools.claims_system import ClaimsSystemClient

log = logging.getLogger(__name__)


def checkpoints_path(settings: Settings) -> Path:
    """LangGraph's checkpoint file, next to the main database."""
    db = settings.db_path
    return db.with_name(f"{db.stem}-checkpoints{db.suffix}")


class RunNotFoundError(LookupError):
    pass


class RunNotAwaitingApprovalError(RuntimeError):
    """Only a run parked at the human gate can be decided."""


class PayoutRequiredError(ValueError):
    """An approval needs an amount: the human's, or the Reviewer's recommendation.

    A Reviewer that ends on ``deny`` or ``needs_info`` recommends no payout, so
    approving such a run means the human must name the amount themselves.
    """


def recommendation_of(state: ClaimState) -> str | None:
    """The run's outcome in the ground-truth vocabulary, for grading.

    A run a guard stopped is ``needs_manual_review`` whatever the Reviewer
    last said; otherwise it is the Reviewer's final, non-send-back decision.
    """
    if state.status == RunStatus.NEEDS_MANUAL_REVIEW:
        return ClaimOutcome.MANUAL_REVIEW.value
    if state.reviewer is not None and state.reviewer.decision != ReviewDecision.SEND_BACK:
        return state.reviewer.decision.value
    return None


class ClaimRunner:
    def __init__(
        self,
        settings: Settings,
        *,
        llm: LLMClient,
        claims: ClaimsSystemClient,
        record_llm_calls: bool = True,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._claims = claims
        self._record = record_llm_calls
        self._per_run_llm: dict[str, LLMClient] = {}

    async def __aenter__(self) -> Self:
        self._conn = connect(self._settings.db_path)
        self.runs = RunStore(self._conn)
        self.llm_calls = LlmCallStore(self._conn)
        # Checkpoints get their own file. Two connections writing one SQLite
        # file from one event loop can deadlock: the checkpointer opens a write
        # and awaits its commit, and a synchronous audit-log write that runs in
        # between blocks the loop the commit needs. One writer per file avoids it.
        self._aconn = await aiosqlite.connect(str(checkpoints_path(self._settings)))
        checkpointer = AsyncSqliteSaver(
            self._aconn, serde=JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)
        )
        s = self._settings
        deps = NodeDeps(
            limits=Limits.from_settings(s),
            efforts=Efforts(s.extractor_effort, s.investigator_effort, s.reviewer_effort),
            llm_for=self._llm_for,
            claims=self._claims,
            store=self.runs,
        )
        self.graph: ClaimGraph = build_graph(deps, checkpointer)
        return self

    @property
    def conn(self) -> sqlite3.Connection:
        """The run database, for read-only reporting."""
        return self._conn

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._aconn.close()
        self._conn.close()

    def _llm_for(self, run_id: str) -> LLMClient:
        if not self._record:
            return self._llm
        if run_id not in self._per_run_llm:
            self._per_run_llm[run_id] = RecordingClient(self._llm, self.llm_calls, run_id)
        return self._per_run_llm[run_id]

    def _config(self, run_id: str) -> RunnableConfig:
        return RunnableConfig(
            configurable={"thread_id": run_id},
            recursion_limit=self._settings.recursion_limit,
        )

    async def state(self, run_id: str) -> ClaimState:
        snapshot = await self.graph.aget_state(self._config(run_id))
        if not snapshot.values:
            raise RunNotFoundError(run_id)
        return ClaimState.model_validate(snapshot.values)

    async def _sync_run_row(self, run_id: str) -> RunRecord:
        snapshot = await self.graph.aget_state(self._config(run_id))
        state = ClaimState.model_validate(snapshot.values)
        parked = Node.HUMAN_GATE.value in snapshot.next
        self.runs.update_run(
            run_id,
            status=RunStatus.AWAITING_APPROVAL if parked else state.status,
            terminal_reason=state.terminal_reason,
            step_count=state.step_count,
            llm_calls=state.llm_calls,
            cost_usd=state.cost_usd,
            input_tokens=state.input_tokens,
            output_tokens=state.output_tokens,
            node_path=state.node_path,
            recommendation=recommendation_of(state),
        )
        record = self.runs.get_run(run_id)
        assert record is not None
        return record

    def create(
        self,
        claim: ClaimInput,
        *,
        run_id: str | None = None,
        ground_truth: ClaimOutcome | None = None,
    ) -> str:
        """Register a run without starting it, so a caller can hand back its id first."""
        run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
        self.runs.create_run(
            run_id=run_id,
            claim_id=claim.claim_id,
            ground_truth=ground_truth.value if ground_truth else None,
        )
        return run_id

    async def execute(self, run_id: str, claim: ClaimInput) -> RunRecord:
        """Run a created run until it parks at the human gate or ends."""
        return await self._invoke(run_id, ClaimState(run_id=run_id, input=claim))

    async def start(
        self,
        claim: ClaimInput,
        *,
        run_id: str | None = None,
        ground_truth: ClaimOutcome | None = None,
    ) -> RunRecord:
        """Create a run and execute it: ``create`` then ``execute``."""
        run_id = self.create(claim, run_id=run_id, ground_truth=ground_truth)
        return await self.execute(run_id, claim)

    async def _invoke(self, run_id: str, graph_input: ClaimState | Command[object]) -> RunRecord:
        """Drive the graph, and give a run that raises a defined ending.

        The graph's own rules end every run it controls. What it can't control
        (the claims system unreachable, or refusing a write for a reason other
        than the token) used to escape as an exception and leave the run
        ``running`` forever. It now ends in manual review with reason
        ``error`` and the message kept on the row.
        """
        try:
            await self.graph.ainvoke(graph_input, self._config(run_id))
        except Exception as exc:
            log.exception("run %s raised; ending it in manual review", run_id)
            self.runs.mark_error(run_id, f"{type(exc).__name__}: {exc}")
            record = self.runs.get_run(run_id)
            assert record is not None
            return record
        return await self._sync_run_row(run_id)

    def _require_parked(self, run_id: str) -> RunRecord:
        record = self.runs.get_run(run_id)
        if record is None:
            raise RunNotFoundError(run_id)
        if record.status != RunStatus.AWAITING_APPROVAL:
            raise RunNotAwaitingApprovalError(
                f"run {run_id} is {record.status.value}, not awaiting approval"
            )
        return record

    async def decide(
        self, run_id: str, request: ApprovalRequest, *, payout_usd: float | None = None
    ) -> RunRecord:
        """A human's decision: mint and store the HMAC token, then resume the run.

        Approving with no ``payout_usd`` pays the Reviewer's recommended amount;
        if the Reviewer recommended none, the approval is refused before any
        token is minted.
        """
        record = self._require_parked(run_id)
        if request.decision == ApprovalDecision.APPROVE and payout_usd is None:
            reviewer = (await self.state(run_id)).reviewer
            if reviewer is None or reviewer.recommended_payout_usd is None:
                raise PayoutRequiredError(
                    f"run {run_id}: the Reviewer recommended no payout, so an approval "
                    "must name the amount"
                )
        token = ApprovalToken.mint(self._settings.approval_secret, run_id, record.claim_id, request)
        self.runs.record_approval(token)
        return await self.resume(
            run_id,
            GateDecision(
                decision=token.decision,
                approval_id=token.approval_id,
                actor=token.actor,
                payout_usd=payout_usd,
            ),
        )

    async def resume(self, run_id: str, gate: GateDecision) -> RunRecord:
        """Resume a parked run with a gate decision as given, token included.

        ``decide`` is the normal path. Calling this directly with a token that
        wasn't minted for this run is how the tests prove the claims system,
        not the orchestrator, is what enforces the gate.
        """
        self._require_parked(run_id)
        return await self._invoke(run_id, Command(resume=gate.model_dump(mode="json")))
