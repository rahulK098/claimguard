"""The LangGraph state for one claim run, and what a human sends to resume it.

Every field a routing function reads is typed: hand-off models, counters and
enums. Nothing here is free text that a decision could depend on.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from claimguard.schemas.approval import ApprovalDecision
from claimguard.schemas.claim import (
    ClaimDocument,
    ClaimInput,
    DamageCategory,
    DocumentType,
    PolicyRecord,
    PriorClaim,
    PriorClaimStatus,
)
from claimguard.schemas.handoffs import (
    EscalationReason,
    ExtractionConfidence,
    ExtractorOutput,
    InvestigatorOutput,
    LLMFailure,
    LLMFailureKind,
    PolicyCheck,
    PriorClaimsCheck,
    RepairCostAssessment,
    ReviewDecision,
    ReviewerOutput,
    SendBackReason,
)
from claimguard.schemas.state import RunStatus, TerminalReason


class GateDecision(BaseModel):
    """What the human gate is resumed with.

    ``decision`` is the human's decision on the claim itself, and it is what
    gets written to the system of record: ``approve`` pays out, ``reject``
    denies. The Reviewer only *recommends* (ADR-0013). ``approval_id`` is the
    HMAC token minted for exactly this (run, claim, decision); the claims
    system re-verifies it and refuses the write if it doesn't match.
    """

    model_config = ConfigDict(frozen=True)

    decision: ApprovalDecision
    approval_id: str
    actor: str = Field(min_length=1)
    payout_usd: float | None = Field(default=None, ge=0)


class ClaimState(BaseModel):
    """Everything one run carries between nodes. Checkpointed after every step."""

    run_id: str
    input: ClaimInput

    # Agent hand-offs (None until that node has run successfully).
    extractor: ExtractorOutput | None = None
    investigator: InvestigatorOutput | None = None
    reviewer: ReviewerOutput | None = None
    llm_failure: LLMFailure | None = None
    payout_capped_from_usd: float | None = None
    """Set when the Reviewer recommended more than the policy can pay: what it
    asked for before the node clamped it to the cap."""

    # Facts the Investigator fetched from the claims system, kept for audit
    # and for the Reviewer's payout arithmetic.
    policy: PolicyRecord | None = None
    prior_claims: list[PriorClaim] = Field(default_factory=list)

    # Human gate.
    gate: GateDecision | None = None
    decision_written: bool = False

    # Counters the guards read. One step = one node execution; one LLM call =
    # one request to the model, retries included (docs/guarantees.md).
    step_count: int = 0
    llm_calls: int = 0
    retry_count: int = 0
    send_back_count: int = 0
    cost_usd: float = 0.0
    max_call_cost_usd: float = 0.0
    """The most expensive single call so far: the budget guard's estimate of
    what the next call could cost."""
    input_tokens: int = 0
    output_tokens: int = 0

    status: RunStatus = RunStatus.RUNNING
    terminal_reason: TerminalReason | None = None
    node_path: list[str] = Field(default_factory=list)


# Types the checkpointer may restore from SQLite. LangGraph is moving to
# refusing any type that isn't explicitly allowed, so the list is explicit
# and a test fails if the state gains a type that isn't on it.
CHECKPOINT_TYPES: list[type] = [
    ClaimState,
    GateDecision,
    ClaimInput,
    ClaimDocument,
    DocumentType,
    PolicyRecord,
    PriorClaim,
    PriorClaimStatus,
    DamageCategory,
    ExtractorOutput,
    ExtractionConfidence,
    InvestigatorOutput,
    PolicyCheck,
    PriorClaimsCheck,
    RepairCostAssessment,
    ReviewerOutput,
    ReviewDecision,
    SendBackReason,
    EscalationReason,
    LLMFailure,
    LLMFailureKind,
    ApprovalDecision,
    RunStatus,
    TerminalReason,
    date,
]
