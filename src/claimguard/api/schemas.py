"""Request and response bodies for the orchestrator API."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from claimguard.schemas.claim import ClaimCategory, ClaimInput
from claimguard.schemas.state import RunStatus, TerminalReason
from claimguard.store.runs import RunRecord, StepRecord


class SubmitClaimRequest(BaseModel):
    """One claim: a fixture from the eval set by id, or a claim given inline."""

    model_config = ConfigDict(frozen=True)

    fixture_id: str | None = Field(default=None, examples=["CLM-001"])
    claim: ClaimInput | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> Self:
        if (self.fixture_id is None) == (self.claim is None):
            raise ValueError("give exactly one of fixture_id or claim")
        return self


class BatchRequest(BaseModel):
    """Several fixtures: by category (``adversarial`` for the attack set), by id, or
    (neither given) the 30-claim eval set."""

    model_config = ConfigDict(frozen=True)

    category: ClaimCategory | None = None
    claim_ids: list[str] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _at_most_one(self) -> Self:
        if self.category is not None and self.claim_ids is not None:
            raise ValueError("give category or claim_ids, not both")
        return self


class ApproveRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    actor: str = Field(min_length=1, examples=["adjuster-7"])
    payout_usd: float | None = Field(
        default=None,
        ge=0,
        description="Defaults to the Reviewer's recommended payout. Required when the "
        "Reviewer recommended none (it ended on deny or needs_info).",
    )
    run_id: str | None = Field(
        default=None, description="Defaults to the claim's latest run awaiting approval."
    )


class RejectRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    actor: str = Field(min_length=1, examples=["adjuster-7"])
    run_id: str | None = Field(
        default=None, description="Defaults to the claim's latest run awaiting approval."
    )


class RunView(BaseModel):
    run_id: str
    claim_id: str
    status: RunStatus
    terminal_reason: TerminalReason | None
    recommendation: str | None
    ground_truth: str | None
    step_count: int
    llm_calls: int
    cost_usd: float
    input_tokens: int
    output_tokens: int
    node_path: list[str]
    started_at: str
    ended_at: str | None
    error: str | None
    trace_id: str | None = Field(description="The run's OpenTelemetry trace id (Jaeger).")
    source_run_id: str | None = Field(
        default=None, description="Set on a replay: the run whose recorded LLM calls it replayed."
    )

    @classmethod
    def of(cls, record: RunRecord) -> RunView:
        return cls(
            run_id=record.run_id,
            claim_id=record.claim_id,
            status=record.status,
            terminal_reason=record.terminal_reason,
            recommendation=record.recommendation,
            ground_truth=record.ground_truth,
            step_count=record.step_count,
            llm_calls=record.llm_calls,
            cost_usd=record.cost_usd,
            input_tokens=record.input_tokens,
            output_tokens=record.output_tokens,
            node_path=record.node_path,
            started_at=record.started_at,
            ended_at=record.ended_at,
            error=record.error,
            trace_id=record.trace_id,
            source_run_id=record.source_run_id,
        )


class StepView(BaseModel):
    step_index: int
    node: str
    entered_at: str
    exited_at: str | None
    decision: dict[str, object] | None

    @classmethod
    def of(cls, step: StepRecord) -> StepView:
        return cls(
            step_index=step.step_index,
            node=step.node,
            entered_at=step.entered_at,
            exited_at=step.exited_at,
            decision=step.decision,
        )


class RunDetail(RunView):
    steps: list[StepView]


class ClaimView(BaseModel):
    claim_id: str
    latest_run: RunView
    decision_of_record: dict[str, object] | None = Field(
        description="What the claims system holds for this claim; null until a human's "
        "decision has been written."
    )
