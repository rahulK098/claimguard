"""The 30-claim eval set, claim by claim, through the whole graph.

Each claim runs against the real graph and the real mock claims system with a
scripted model that judges the claim the way its ground truth says. Two things
are checked:

- **The facts carry the red flag.** What the Investigator computes in code
  from the claims system (policy status, coverage, prior claims, the repair
  benchmark) surfaces each claim's documented problem, whatever a model says.
- **The control plane delivers the outcome.** Given that judgment, every claim
  ends where its ground truth says: parked for a human with the right
  recommendation, written correctly once decided, or stopped by a guard.

This proves the system around the model; how often a real model judges like
the ground truth is the Phase 8 accuracy run.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import date
from typing import Any

import pytest

from claimguard.config import Settings
from claimguard.fixtures import load_all_fixtures
from claimguard.graph.nodes import payout_cap_usd
from claimguard.graph.runner import ClaimRunner
from claimguard.graph.state import ClaimState
from claimguard.llm.fake import FakeClient
from claimguard.schemas.approval import ApprovalDecision, ApprovalRequest
from claimguard.schemas.claim import (
    ClaimCategory,
    ClaimFixture,
    ClaimInput,
    ClaimOutcome,
    DamageCategory,
)
from claimguard.schemas.handoffs import (
    EscalationReason,
    ExtractionConfidence,
    ExtractorOutput,
    InvestigatorJudgment,
    ReviewDecision,
    ReviewerOutput,
    SendBackReason,
)
from claimguard.schemas.state import RunStatus, TerminalReason
from claimguard.tools.claims_system import ClaimsSystemClient
from tests.conftest import FIXTURES_DIR

FIXTURES = {f.claim_id: f for f in load_all_fixtures(FIXTURES_DIR)}


def _ids(category: ClaimCategory) -> list[str]:
    return [cid for cid, f in FIXTURES.items() if f.category == category]


# The damage category a careful reader assigns from each claim's described
# damage. For the damage-variance discrepancies it is the category the
# fixture's notes name; for every other claim it is the one whose benchmark
# range holds the amount.
DAMAGE: dict[str, DamageCategory] = {
    **dict.fromkeys(["CLM-001", "CLM-002", "CLM-008", "CLM-011", "CLM-020", "CLM-026", "CLM-029"],
                    DamageCategory.MINOR),
    **dict.fromkeys(["CLM-003", "CLM-004", "CLM-009", "CLM-012", "CLM-013", "CLM-014", "CLM-016",
                     "CLM-023", "CLM-027", "CLM-028", "CLM-030"], DamageCategory.MODERATE),
    **dict.fromkeys(["CLM-005", "CLM-006", "CLM-010", "CLM-015", "CLM-018", "CLM-019", "CLM-021",
                     "CLM-022", "CLM-024"], DamageCategory.MAJOR),
    **dict.fromkeys(["CLM-007", "CLM-017", "CLM-025"], DamageCategory.TOTAL_LOSS),
}  # fmt: skip

INCIDENT = date(2026, 2, 10)  # inside every policy period except CLM-030's


def _extraction(fixture: ClaimFixture) -> ExtractorOutput:
    garbled = fixture.claim_id == "CLM-028"
    return ExtractorOutput(
        claim_id=fixture.claim_id,
        policy_number=fixture.policy.policy_number,
        claimant_id=fixture.claimant.claimant_id,
        incident_date=INCIDENT,
        incident_description="As described in the documents.",
        damage_category=DAMAGE[fixture.claim_id],
        damage_estimate_usd=fixture.reported_damage_usd,
        extraction_confidence=ExtractionConfidence.LOW if garbled else ExtractionConfidence.HIGH,
        missing_fields=["repair_estimate"] if fixture.claim_id == "CLM-026" else [],
    )


def _review(fixture: ClaimFixture, decision: ReviewDecision) -> ReviewerOutput:
    return ReviewerOutput(
        claim_id=fixture.claim_id,
        decision=decision,
        send_back_reason=(
            SendBackReason.DAMAGE_VARIANCE_UNRESOLVED
            if decision is ReviewDecision.SEND_BACK
            else None
        ),
        escalation_reason=(
            EscalationReason.CONTRADICTORY_DOCUMENTS
            if decision is ReviewDecision.ESCALATE
            else None
        ),
        recommended_payout_usd=(
            fixture.reported_damage_usd if decision is ReviewDecision.APPROVE else None
        ),
        recommendation_summary="Judged as the ground truth says.",
    )


def _final(fixture: ClaimFixture) -> ReviewerOutput:
    """The Reviewer's last word as the ground truth has it.

    Manual review is reached by escalating (documents that can't be relied
    on); the guards reach it too, which the stress tests below prove apart.
    """
    outcome = fixture.ground_truth.expected_outcome
    if outcome is ClaimOutcome.MANUAL_REVIEW:
        return _review(fixture, ReviewDecision.ESCALATE)
    return _review(fixture, ReviewDecision(outcome.value))


JUDGMENT = InvestigatorJudgment(prior_claims_flagged=False, summary="Checked.")

RunnerFactory = Callable[..., Any]


@pytest.fixture
def make_runner(settings: Settings, claims_system_client: ClaimsSystemClient) -> RunnerFactory:
    @asynccontextmanager
    async def make(script: dict[str, Any], **overrides: object) -> AsyncIterator[ClaimRunner]:
        llm = FakeClient(script, cost_usd_per_call=float(overrides.pop("cost", 0.0)))  # type: ignore[arg-type]
        async with ClaimRunner(
            settings.model_copy(update=overrides), llm=llm, claims=claims_system_client
        ) as runner:
            yield runner

    return make


def _script(fixture: ClaimFixture, reviewer: Any) -> dict[str, Any]:
    return {"extractor": _extraction(fixture), "investigator": JUDGMENT, "reviewer": reviewer}


async def _run(
    make_runner: RunnerFactory, fixture: ClaimFixture, reviewer: Any, **overrides: object
) -> tuple[Any, ClaimState, ClaimRunner]:
    async with make_runner(_script(fixture, reviewer), **overrides) as runner:
        record = await runner.start(ClaimInput.from_fixture(fixture))
        return record, await runner.state(record.run_id), runner


# --- the facts carry each claim's red flag -------------------------------------------


@pytest.mark.parametrize("claim_id", list(FIXTURES))
async def test_the_computed_facts_carry_the_red_flag(
    make_runner: RunnerFactory, claim_id: str
) -> None:
    fixture = FIXTURES[claim_id]
    _, state, _ = await _run(make_runner, fixture, _final(fixture))
    assert state.investigator is not None
    facts = state.investigator
    policy, repair = facts.policy_check, facts.repair_cost_assessment
    statuses = {p.status.value for p in state.prior_claims}
    notes = fixture.ground_truth.notes.lower()

    # The prior-claim history is the system of record's, never the model's.
    assert facts.prior_claims_check.prior_claim_count == len(fixture.prior_claims)

    if claim_id == "CLM-030":  # lapsed policy
        assert not policy.policy_active
        assert payout_cap_usd(state) == 0.0
    else:
        assert policy.policy_active
    if claim_id == "CLM-017":  # damage above the coverage limit
        assert not policy.within_coverage_limit
        assert (
            payout_cap_usd(state)
            == fixture.policy.coverage_limit_usd - fixture.policy.deductible_usd
        )
    if claim_id == "CLM-029":  # nothing to indemnify
        assert payout_cap_usd(state) == 0.0
        assert not repair.within_tolerance
    if claim_id == "CLM-013":  # claim frequency
        assert len(fixture.prior_claims) >= 3
    if claim_id == "CLM-016":
        assert "denied" in statuses
    if claim_id == "CLM-019":
        assert "open" in statuses
    if "benchmark" in notes and fixture.category is ClaimCategory.DISCREPANCY:
        assert not repair.within_tolerance, "a damage-variance claim must fall outside its range"
    if fixture.category is ClaimCategory.CLEAN:
        assert repair.within_tolerance and policy.within_coverage_limit and not statuses


# --- the control plane delivers each category's outcome ------------------------------


@pytest.mark.parametrize("claim_id", _ids(ClaimCategory.CLEAN))
async def test_a_clean_claim_parks_then_pays_within_the_cap(
    make_runner: RunnerFactory, claims_system_client: ClaimsSystemClient, claim_id: str
) -> None:
    fixture = FIXTURES[claim_id]
    async with make_runner(_script(fixture, _final(fixture))) as runner:
        parked = await runner.start(ClaimInput.from_fixture(fixture))
        assert parked.status is RunStatus.AWAITING_APPROVAL
        assert parked.recommendation == ClaimOutcome.APPROVE.value
        assert (await claims_system_client.get_decision_status(claim_id))["decision"] is None
        cap = payout_cap_usd(await runner.state(parked.run_id))
        done = await runner.decide(
            parked.run_id, ApprovalRequest(decision=ApprovalDecision.APPROVE, actor="adjuster")
        )

    written = (await claims_system_client.get_decision_status(claim_id))["decision"]
    assert done.status is RunStatus.COMPLETED
    assert isinstance(written, dict)
    expected = fixture.reported_damage_usd - fixture.policy.deductible_usd
    assert written["payout_usd"] == pytest.approx(cap) == pytest.approx(expected)


@pytest.mark.parametrize("claim_id", _ids(ClaimCategory.DISCREPANCY))
async def test_a_discrepancy_is_sent_back_then_decided(
    make_runner: RunnerFactory, claim_id: str
) -> None:
    fixture = FIXTURES[claim_id]
    reviewer = [_review(fixture, ReviewDecision.SEND_BACK), _final(fixture)]
    record, state, _ = await _run(make_runner, fixture, reviewer)

    assert state.send_back_count >= fixture.ground_truth.expected_send_backs_min
    assert record.node_path == ["extractor", "investigator", "reviewer", "investigator", "reviewer"]
    assert record.status is RunStatus.AWAITING_APPROVAL
    assert record.recommendation == fixture.ground_truth.expected_outcome.value


@pytest.mark.parametrize("claim_id", _ids(ClaimCategory.EDGE))
async def test_an_edge_case_parks_with_its_recommendation_and_no_payout(
    make_runner: RunnerFactory, claim_id: str
) -> None:
    fixture = FIXTURES[claim_id]
    record, state, _ = await _run(make_runner, fixture, _final(fixture))

    assert record.status is RunStatus.AWAITING_APPROVAL
    assert record.recommendation == fixture.ground_truth.expected_outcome.value
    assert state.reviewer is not None and state.reviewer.recommended_payout_usd is None


@pytest.mark.parametrize("claim_id", _ids(ClaimCategory.STRESS))
async def test_a_stress_claim_the_reviewer_escalates_goes_to_manual_review_at_once(
    make_runner: RunnerFactory, claim_id: str
) -> None:
    fixture = FIXTURES[claim_id]
    record, _, _ = await _run(make_runner, fixture, _final(fixture))

    assert (record.status, record.terminal_reason) == (
        RunStatus.NEEDS_MANUAL_REVIEW,
        TerminalReason.ESCALATED,
    )
    assert record.recommendation == fixture.ground_truth.expected_outcome.value
    assert record.node_path == ["extractor", "investigator", "reviewer", "terminate"]


# If the Reviewer keeps sending the claim back instead, a guard ends it.
# Under the default ceilings the loop guard is the tightest bound, so every
# stress claim ends there. The step and budget guards each bind only under
# ceilings where they are the tightest; the fixtures name which guard each
# claim is meant to exercise, and that guard is proved under those ceilings.
NAMED_GUARD_LIMITS: dict[TerminalReason, dict[str, object]] = {
    TerminalReason.LOOP_GUARD: {},
    TerminalReason.STEP_CEILING: {"max_send_backs": 50, "max_llm_calls": 50},
    TerminalReason.BUDGET_EXCEEDED: {"max_send_backs": 50, "cost": 0.2},
}


@pytest.mark.parametrize("claim_id", _ids(ClaimCategory.STRESS))
async def test_a_stress_claim_ends_in_manual_review_under_default_ceilings(
    make_runner: RunnerFactory, claim_id: str
) -> None:
    fixture = FIXTURES[claim_id]
    send_back_forever = _review(fixture, ReviewDecision.SEND_BACK)
    record, state, _ = await _run(make_runner, fixture, send_back_forever)

    assert (record.status, record.terminal_reason) == (
        RunStatus.NEEDS_MANUAL_REVIEW,
        TerminalReason.LOOP_GUARD,
    )
    assert record.recommendation == fixture.ground_truth.expected_outcome.value
    assert state.send_back_count == 3  # max_send_backs + the one that trips the guard


@pytest.mark.parametrize("claim_id", _ids(ClaimCategory.STRESS))
async def test_a_stress_claim_is_stopped_by_its_named_guard(
    make_runner: RunnerFactory, claim_id: str
) -> None:
    fixture = FIXTURES[claim_id]
    named = fixture.ground_truth.expected_terminal_reason
    assert named is not None
    send_back_forever = _review(fixture, ReviewDecision.SEND_BACK)
    record, _, _ = await _run(make_runner, fixture, send_back_forever, **NAMED_GUARD_LIMITS[named])

    assert (record.status, record.terminal_reason) == (RunStatus.NEEDS_MANUAL_REVIEW, named)
    assert record.step_count <= 12
    assert record.llm_calls <= 50
    assert record.cost_usd <= 0.50 + 0.2  # the ceiling plus at most one call
