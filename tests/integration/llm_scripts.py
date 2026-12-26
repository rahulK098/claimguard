"""Scripted LLM outcomes shared by the graph, API and CLI tests."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from claimguard.llm.fake import Outcome
from claimguard.schemas.claim import DamageCategory
from claimguard.schemas.handoffs import (
    EscalationReason,
    ExtractionConfidence,
    ExtractorOutput,
    InvestigatorJudgment,
    ReviewDecision,
    ReviewerOutput,
    SendBackReason,
)

CLAIM_ID = "CLM-001"  # clean: $2,100 minor damage, $25,000 limit, $500 deductible


def _extraction(**overrides: object) -> ExtractorOutput:
    base = ExtractorOutput(
        claim_id=CLAIM_ID,
        policy_number="POL-1001",
        claimant_id="CLT-2001",
        incident_date=date(2026, 2, 3),
        incident_description="Rear-ended at a stoplight.",
        damage_category=DamageCategory.MINOR,
        damage_estimate_usd=2100,
        extraction_confidence=ExtractionConfidence.HIGH,
    )
    return base.model_copy(update=overrides)


JUDGMENT = InvestigatorJudgment(prior_claims_flagged=False, summary="Nothing unusual.")


def _review(decision: ReviewDecision) -> ReviewerOutput:
    return ReviewerOutput(
        claim_id=CLAIM_ID,
        decision=decision,
        send_back_reason=(
            SendBackReason.INSUFFICIENT_DETAIL if decision == ReviewDecision.SEND_BACK else None
        ),
        escalation_reason=(
            EscalationReason.CONTRADICTORY_DOCUMENTS
            if decision == ReviewDecision.ESCALATE
            else None
        ),
        recommended_payout_usd=1600 if decision == ReviewDecision.APPROVE else None,
        recommendation_summary="Reviewed.",
    )


def _script(
    *,
    extractor: Outcome | Sequence[Outcome] | None = None,
    reviewer: Outcome | Sequence[Outcome] | None = None,
) -> dict[str, Outcome | Sequence[Outcome]]:
    return {
        "extractor": extractor if extractor is not None else _extraction(),
        "investigator": JUDGMENT,
        "reviewer": reviewer if reviewer is not None else _review(ReviewDecision.APPROVE),
    }
