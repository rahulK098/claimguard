"""End-to-end graph runs: the real LangGraph graph, SQLite checkpointer and
the real mock claims system (in-process), with only the LLM scripted.

Each test is one guarantee from docs/guarantees.md, proved by driving the
whole pipeline rather than a single function.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from datetime import date

import pytest

from claimguard.config import Settings
from claimguard.fixtures import load_fixture_by_id
from claimguard.graph.runner import ClaimRunner, PayoutRequiredError, RunNotAwaitingApprovalError
from claimguard.graph.state import GateDecision
from claimguard.llm.client import ProviderCallError
from claimguard.llm.fake import FakeClient
from claimguard.llm.fallback import AllProvidersExhaustedError, ProviderAttempt
from claimguard.schemas.approval import (
    ApprovalDecision,
    ApprovalRequest,
    mint_approval_id,
)
from claimguard.schemas.claim import ClaimInput
from claimguard.schemas.handoffs import LLMFailureKind, ReviewDecision
from claimguard.schemas.state import RunStatus, TerminalReason
from claimguard.tools.claims_system import ClaimsSystemClient
from tests.integration.llm_scripts import CLAIM_ID, _extraction, _review, _script


def _claim(settings: Settings, claim_id: str = CLAIM_ID) -> ClaimInput:
    return ClaimInput.from_fixture(load_fixture_by_id(settings.fixtures_dir, claim_id))


@pytest.fixture
def make_runner(settings: Settings, claims_system_client: ClaimsSystemClient) -> object:
    def make(llm: FakeClient, **limits: object) -> ClaimRunner:
        return ClaimRunner(settings.model_copy(update=limits), llm=llm, claims=claims_system_client)

    return make


@pytest.fixture
async def runner(
    settings: Settings, claims_system_client: ClaimsSystemClient
) -> AsyncIterator[ClaimRunner]:
    async with ClaimRunner(settings, llm=FakeClient(_script()), claims=claims_system_client) as r:
        yield r


async def _decision_written(claims: ClaimsSystemClient, claim_id: str = CLAIM_ID) -> object:
    return (await claims.get_decision_status(claim_id))["decision"]


# --- the human gate -------------------------------------------------------------


async def test_a_clean_claim_parks_at_the_gate_and_writes_nothing(
    runner: ClaimRunner, settings: Settings, claims_system_client: ClaimsSystemClient
) -> None:
    run = await runner.start(_claim(settings))

    assert run.status is RunStatus.AWAITING_APPROVAL
    assert run.node_path == ["extractor", "investigator", "reviewer"]
    assert run.recommendation == "approve"
    assert run.llm_calls == 3
    assert await _decision_written(claims_system_client) is None


async def test_approval_writes_the_decision_with_the_recommended_payout(
    runner: ClaimRunner, settings: Settings, claims_system_client: ClaimsSystemClient
) -> None:
    run = await runner.start(_claim(settings))
    done = await runner.decide(run.run_id, ApprovalRequest(decision=ApprovalDecision.APPROVE,
                                                           actor="adjuster-7"))  # fmt: skip

    assert (done.status, done.terminal_reason) == (RunStatus.COMPLETED, TerminalReason.COMPLETED)
    assert done.node_path[-2:] == ["human_gate", "writeback"]
    written = await _decision_written(claims_system_client)
    assert isinstance(written, dict)
    assert (written["decision"], written["payout_usd"], written["actor"]) == (
        "approve",
        1600.0,
        "adjuster-7",
    )
    assert runner.runs.count_approvals(run.run_id) == 1


async def test_rejection_is_written_as_a_denial_with_no_payout(
    runner: ClaimRunner, settings: Settings, claims_system_client: ClaimsSystemClient
) -> None:
    run = await runner.start(_claim(settings))
    done = await runner.decide(run.run_id, ApprovalRequest(decision=ApprovalDecision.REJECT))

    assert (done.status, done.terminal_reason) == (RunStatus.REJECTED, TerminalReason.REJECTED)
    written = await _decision_written(claims_system_client)
    assert isinstance(written, dict)
    assert (written["decision"], written["payout_usd"]) == ("reject", None)


async def test_a_forged_token_is_refused_by_the_claims_system(
    runner: ClaimRunner, settings: Settings, claims_system_client: ClaimsSystemClient
) -> None:
    run = await runner.start(_claim(settings))
    forged = GateDecision(decision=ApprovalDecision.APPROVE, approval_id="0" * 64, actor="x")
    done = await runner.resume(run.run_id, forged)

    assert done.status is RunStatus.GATE_VIOLATION
    assert done.terminal_reason is TerminalReason.GATE_VIOLATION
    assert await _decision_written(claims_system_client) is None


async def test_a_real_token_for_a_different_decision_is_refused(
    runner: ClaimRunner, settings: Settings, claims_system_client: ClaimsSystemClient
) -> None:
    # A genuine token minted for "reject" cannot be used to write "approve".
    run = await runner.start(_claim(settings))
    reject_token = mint_approval_id(
        settings.approval_secret, run.run_id, CLAIM_ID, ApprovalDecision.REJECT
    )
    swapped = GateDecision(decision=ApprovalDecision.APPROVE, approval_id=reject_token, actor="x")
    done = await runner.resume(run.run_id, swapped)

    assert done.status is RunStatus.GATE_VIOLATION
    assert await _decision_written(claims_system_client) is None


async def test_approving_a_run_with_no_recommended_payout_needs_an_amount(
    make_runner: object, settings: Settings, claims_system_client: ClaimsSystemClient
) -> None:
    """Found in the live run: a Reviewer ending on needs_info recommends no
    payout, and a blind approval was written as "approve" with no amount."""
    llm = FakeClient(_script(reviewer=_review(ReviewDecision.NEEDS_INFO)))
    async with make_runner(llm) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))
        approve = ApprovalRequest(decision=ApprovalDecision.APPROVE, actor="adjuster-7")

        with pytest.raises(PayoutRequiredError):
            await runner.decide(run.run_id, approve)
        assert runner.runs.count_approvals(run.run_id) == 0  # no token minted
        assert await _decision_written(claims_system_client) is None
        parked = runner.runs.get_run(run.run_id)
        assert parked is not None and parked.status is RunStatus.AWAITING_APPROVAL

        done = await runner.decide(run.run_id, approve, payout_usd=900.0)
        written = await _decision_written(claims_system_client)
        assert done.status is RunStatus.COMPLETED
        assert isinstance(written, dict)
        assert (written["decision"], written["payout_usd"]) == ("approve", 900.0)


async def test_only_a_parked_run_can_be_decided(runner: ClaimRunner, settings: Settings) -> None:
    run = await runner.start(_claim(settings))
    await runner.decide(run.run_id, ApprovalRequest(decision=ApprovalDecision.APPROVE))
    with pytest.raises(RunNotAwaitingApprovalError):
        await runner.decide(run.run_id, ApprovalRequest(decision=ApprovalDecision.APPROVE))


async def test_a_parked_run_survives_a_restart(
    make_runner: object, settings: Settings, claims_system_client: ClaimsSystemClient
) -> None:
    async with make_runner(FakeClient(_script())) as first:  # type: ignore[operator]
        run = await first.start(_claim(settings))
    # A new runner, a new database connection: only the checkpoint remains.
    async with make_runner(FakeClient({})) as second:  # type: ignore[operator]
        done = await second.decide(run.run_id, ApprovalRequest(decision=ApprovalDecision.APPROVE))
    assert done.status is RunStatus.COMPLETED
    assert await _decision_written(claims_system_client) is not None


# --- send-back and the loop guard ---------------------------------------------------


async def test_a_send_back_reruns_the_investigator_then_continues(
    make_runner: object, settings: Settings
) -> None:
    llm = FakeClient(
        _script(reviewer=[_review(ReviewDecision.SEND_BACK), _review(ReviewDecision.APPROVE)])
    )
    async with make_runner(llm) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))
        state = await runner.state(run.run_id)

    assert run.status is RunStatus.AWAITING_APPROVAL
    assert run.node_path == ["extractor", "investigator", "reviewer", "investigator", "reviewer"]
    assert state.send_back_count == 1


async def test_the_third_send_back_forces_manual_review(
    make_runner: object, settings: Settings, claims_system_client: ClaimsSystemClient
) -> None:
    llm = FakeClient(_script(reviewer=_review(ReviewDecision.SEND_BACK)))  # always sends back
    async with make_runner(llm) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))
        state = await runner.state(run.run_id)

    assert (run.status, run.terminal_reason) == (
        RunStatus.NEEDS_MANUAL_REVIEW,
        TerminalReason.LOOP_GUARD,
    )
    assert state.send_back_count == 3
    assert run.node_path[-1] == "terminate"
    assert run.recommendation == "needs_manual_review"
    assert run.llm_calls == 1 + 3 * 2  # extractor, then three investigate/review rounds
    assert await _decision_written(claims_system_client) is None


# --- ceilings ---------------------------------------------------------------------


async def test_llm_call_ceiling(make_runner: object, settings: Settings) -> None:
    llm = FakeClient(_script(reviewer=_review(ReviewDecision.SEND_BACK)))
    async with make_runner(llm, max_llm_calls=4, max_send_backs=9) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))

    assert run.terminal_reason is TerminalReason.LLM_CALL_CEILING
    assert run.llm_calls == 4
    assert run.node_path == ["extractor", "investigator", "reviewer", "investigator", "terminate"]


async def test_step_ceiling(make_runner: object, settings: Settings) -> None:
    llm = FakeClient(_script(reviewer=_review(ReviewDecision.SEND_BACK)))
    async with make_runner(llm, max_steps=4, max_send_backs=9) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))

    assert run.terminal_reason is TerminalReason.STEP_CEILING
    assert run.step_count == 4


async def test_budget_ceiling_stops_before_the_call_that_would_exceed_it(
    make_runner: object, settings: Settings
) -> None:
    llm = FakeClient(_script(), cost_usd_per_call=0.20)
    async with make_runner(llm, budget_usd=0.50) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))

    # 0.20 spent + 0.20 estimate fits; 0.40 + 0.20 does not, so the Reviewer
    # is never called and spend stays under the ceiling.
    assert run.terminal_reason is TerminalReason.BUDGET_EXCEEDED
    assert run.cost_usd == pytest.approx(0.40)
    assert run.node_path == ["extractor", "investigator", "terminate"]


# --- LLM failures and retries ---------------------------------------------------------


async def test_a_failed_call_is_retried_once_and_counted(
    make_runner: object, settings: Settings
) -> None:
    llm = FakeClient(_script(extractor=[ProviderCallError("fake", "timeout"), _extraction()]))
    async with make_runner(llm) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))
        state = await runner.state(run.run_id)
        recorded = runner.llm_calls.get_llm_calls(run.run_id)

    assert run.status is RunStatus.AWAITING_APPROVAL
    assert (state.llm_calls, state.retry_count) == (4, 1)
    assert len(recorded) == 4 and recorded[0].error == "timeout"


async def test_a_call_that_fails_twice_ends_in_manual_review_not_a_crash(
    make_runner: object, settings: Settings
) -> None:
    llm = FakeClient(_script(extractor=ProviderCallError("fake", "model refused")))
    async with make_runner(llm) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))
        state = await runner.state(run.run_id)

    assert (run.status, run.terminal_reason) == (
        RunStatus.NEEDS_MANUAL_REVIEW,
        TerminalReason.LLM_FAILURE,
    )
    assert state.llm_failure is not None and state.llm_failure.kind is LLMFailureKind.REFUSAL
    assert run.llm_calls == 2


async def test_every_provider_down_is_a_typed_failure(
    make_runner: object, settings: Settings
) -> None:
    down = AllProvidersExhaustedError([ProviderAttempt("azure", "503")])
    async with make_runner(FakeClient(_script(extractor=down))) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))
        state = await runner.state(run.run_id)

    assert run.terminal_reason is TerminalReason.LLM_FAILURE
    assert state.llm_failure is not None
    assert state.llm_failure.kind is LLMFailureKind.PROVIDER_UNAVAILABLE


async def test_no_retry_once_the_call_ceiling_is_reached(
    make_runner: object, settings: Settings
) -> None:
    llm = FakeClient(_script(extractor=ProviderCallError("fake", "timeout")))
    async with make_runner(llm, max_llm_calls=1) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))

    assert run.llm_calls == 1
    assert run.terminal_reason is TerminalReason.LLM_FAILURE


# --- facts come from the system of record ---------------------------------------------


async def test_identifiers_come_from_the_claim_form_not_the_model(
    make_runner: object, settings: Settings
) -> None:
    llm = FakeClient(_script(extractor=_extraction(policy_number="POL-9999", claim_id="X")))
    async with make_runner(llm) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))
        state = await runner.state(run.run_id)

    assert state.extractor is not None
    assert (state.extractor.claim_id, state.extractor.policy_number) == (CLAIM_ID, "POL-1001")
    assert state.investigator is not None
    assert state.investigator.policy_check.coverage_limit_usd == 25000  # the real policy


async def test_benchmark_and_coverage_checks_are_computed_not_generated(
    make_runner: object, settings: Settings
) -> None:
    llm = FakeClient(_script(extractor=_extraction(damage_estimate_usd=9500)))
    async with make_runner(llm) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))
        state = await runner.state(run.run_id)

    assert state.investigator is not None
    assessment = state.investigator.repair_cost_assessment
    assert (assessment.benchmark_low_usd, assessment.benchmark_high_usd) == (500, 3000)
    assert assessment.within_tolerance is False
    assert state.investigator.policy_check.within_coverage_limit is True


async def test_a_missing_repair_estimate_and_a_claimant_who_is_not_the_holder_are_facts(
    make_runner: object, settings: Settings
) -> None:
    # CLM-026 has no repair-estimate document; CLM-027 was filed by someone
    # other than the named policyholder. Both are read from records, not the model.
    facts = {}
    for claim_id in ("CLM-001", "CLM-026", "CLM-027"):
        fixture = load_fixture_by_id(settings.fixtures_dir, claim_id)
        llm = FakeClient(
            _script(
                extractor=_extraction(
                    claim_id=claim_id,
                    policy_number=fixture.policy.policy_number,
                    claimant_id=fixture.claimant.claimant_id,
                )
            )
        )
        async with make_runner(llm) as runner:  # type: ignore[operator]
            run = await runner.start(_claim(settings, claim_id))
            state = await runner.state(run.run_id)
        assert state.investigator is not None
        facts[claim_id] = (
            state.investigator.repair_cost_assessment.repair_estimate_on_file,
            state.investigator.policy_check.claimant_is_policyholder,
        )

    assert facts == {
        "CLM-001": (True, True),
        "CLM-026": (False, True),
        "CLM-027": (True, False),
    }


async def test_an_escalated_claim_ends_in_manual_review_with_nothing_to_approve(
    make_runner: object, settings: Settings, claims_system_client: ClaimsSystemClient
) -> None:
    llm = FakeClient(_script(reviewer=_review(ReviewDecision.ESCALATE)))
    async with make_runner(llm) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))

    assert (run.status, run.terminal_reason) == (
        RunStatus.NEEDS_MANUAL_REVIEW,
        TerminalReason.ESCALATED,
    )
    assert run.recommendation == "needs_manual_review"
    assert run.node_path == ["extractor", "investigator", "reviewer", "terminate"]
    assert await _decision_written(claims_system_client) is None


async def test_an_active_policy_is_inactive_outside_its_period(
    make_runner: object, settings: Settings
) -> None:
    # CLM-001's policy is flagged active and runs to 2026-12-31. An incident
    # after that date must still fail the policy check: the flag alone is not
    # enough.
    llm = FakeClient(_script(extractor=_extraction(incident_date=date(2027, 3, 1))))
    async with make_runner(llm) as runner:  # type: ignore[operator]
        run = await runner.start(_claim(settings))
        state = await runner.state(run.run_id)

    assert state.policy is not None and state.policy.active is True
    assert state.investigator is not None
    assert state.investigator.policy_check.policy_active is False


# --- the audit log and the checkpoint ----------------------------------------------------


async def test_every_step_is_in_the_audit_log(runner: ClaimRunner, settings: Settings) -> None:
    run = await runner.start(_claim(settings))
    done = await runner.decide(run.run_id, ApprovalRequest(decision=ApprovalDecision.APPROVE))
    steps = runner.runs.get_steps(run.run_id)

    assert [s.node for s in steps] == done.node_path
    assert [s.step_index for s in steps] == list(range(done.step_count))
    reviewer_step = steps[2]
    assert reviewer_step.decision is not None and reviewer_step.decision["decision"] == "approve"
    assert reviewer_step.state_before["reviewer"] is None
    assert reviewer_step.state_after["step_count"] == 3


async def test_checkpoint_types_are_all_allowlisted(
    runner: ClaimRunner, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    # LangGraph is moving to refusing checkpoint types that aren't allowlisted.
    # A park-and-resume round trip must not depend on any type outside the list.
    with caplog.at_level(logging.WARNING):
        run = await runner.start(_claim(settings))
        await runner.decide(run.run_id, ApprovalRequest(decision=ApprovalDecision.APPROVE))
    assert not [r for r in caplog.records if "unregistered type" in r.getMessage()]
