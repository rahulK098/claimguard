"""Graph nodes: the three agents, the human gate, the write, and termination.

Nodes do work and maintain counters; they never decide where the run goes
next (that is ``supervisor``). Every node execution is wrapped by ``_step``,
which counts it, appends it to ``node_path`` and writes one row to the
``steps`` audit table with the state before and after.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, TypeVar

from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt
from opentelemetry.trace import Span, SpanKind
from pydantic import BaseModel, ValidationError

from claimguard.graph import prompts
from claimguard.graph.guards import Limits, may_call_llm
from claimguard.graph.state import ClaimState, GateDecision
from claimguard.graph.supervisor import Node, route
from claimguard.llm.client import LLMClient, LLMResult, ProviderCallError
from claimguard.llm.fallback import AllProvidersExhaustedError
from claimguard.schemas.approval import ApprovalDecision
from claimguard.schemas.claim import DocumentType, PolicyRecord, PriorClaim
from claimguard.schemas.handoffs import (
    ExtractorOutput,
    InvestigatorJudgment,
    InvestigatorOutput,
    LLMFailure,
    LLMFailureKind,
    PolicyCheck,
    PriorClaimsCheck,
    RepairCostAssessment,
    ReviewDecision,
    ReviewerOutput,
)
from claimguard.schemas.state import RunStatus, TerminalReason
from claimguard.store.runs import RunStore
from claimguard.tools.claims_system import ClaimsSystemClient, DecisionRejectedError, NotFoundError
from claimguard.tracing.otel import mark_error, tracer

T = TypeVar("T", bound=BaseModel)
Update = dict[str, Any]


class NodeFn(Protocol):
    """A graph node: LangGraph matches nodes by a parameter named ``state``."""

    def __call__(self, state: ClaimState) -> Awaitable[Update]: ...


@dataclass(frozen=True)
class Efforts:
    extractor: str = "low"
    investigator: str = "medium"
    reviewer: str = "medium"


@dataclass(frozen=True)
class NodeDeps:
    limits: Limits
    efforts: Efforts
    llm_for: Callable[[str], LLMClient]
    """The LLM client for a run: per run so calls are recorded against it."""
    claims: ClaimsSystemClient
    store: RunStore


@dataclass(frozen=True)
class CallOutcome:
    parsed: BaseModel | None
    failure: LLMFailure | None
    counters: Update


def _failure_kind(exc: Exception) -> LLMFailureKind:
    if isinstance(exc, AllProvidersExhaustedError):
        return LLMFailureKind.PROVIDER_UNAVAILABLE
    if isinstance(exc, ValidationError):
        return LLMFailureKind.SCHEMA_VALIDATION
    detail = str(exc).lower()
    if "every configured provider failed" in detail:
        # The same failure replayed from the audit log: ReplayClient re-raises
        # it as a ProviderCallError carrying the original message.
        return LLMFailureKind.PROVIDER_UNAVAILABLE
    if "refus" in detail:
        return LLMFailureKind.REFUSAL
    if "max_tokens" in detail or "max tokens" in detail:
        return LLMFailureKind.MAX_TOKENS
    if "valid" in detail or "schema" in detail or "json" in detail:
        return LLMFailureKind.SCHEMA_VALIDATION
    return LLMFailureKind.PROVIDER_UNAVAILABLE


def max_payable_usd(damage_usd: float, policy: PolicyRecord | None) -> float:
    """Damage capped at the coverage limit, minus the deductible, never negative."""
    if policy is None:
        return 0.0
    return max(0.0, min(damage_usd, policy.coverage_limit_usd) - policy.deductible_usd)


def _same_name(a: str, b: str) -> bool:
    return " ".join(a.casefold().split()) == " ".join(b.casefold().split())


def payout_cap_usd(state: ClaimState) -> float:
    """The most this claim can pay, computed from facts, never from the model.

    The amount on the claim form, lowered to the extracted estimate if that is
    smaller (the model can only lower the cap, never raise it), capped at the
    policy's coverage limit, minus its deductible; and nothing at all unless
    the policy was in force on the incident date (computed in code by the
    Investigator). A Reviewer recommendation above this is clamped to it, and
    a human approval above it is refused.
    """
    investigation = state.investigator
    if investigation is None or not investigation.policy_check.policy_active:
        return 0.0
    damage = state.input.reported_damage_usd
    if state.extractor is not None:
        damage = min(damage, state.extractor.damage_estimate_usd)
    return max_payable_usd(damage, state.policy)


class Nodes:
    def __init__(self, deps: NodeDeps) -> None:
        self._d = deps

    # --- shared machinery -------------------------------------------------

    def step(self, name: Node, fn: NodeFn) -> NodeFn:
        """Count, path-track and audit-log one node execution.

        The row is written only after the node returns. A node that pauses on
        ``interrupt()`` raises before returning, so the human gate is logged
        once, when it resumes, not once per pause.
        """

        async def wrapped(state: ClaimState) -> Update:
            entered_at = datetime.now(UTC).isoformat()
            with _node_span(name, state) as span:
                update = await fn(state)
                update["step_count"] = state.step_count + 1
                update["node_path"] = [*state.node_path, name.value]
                after = state.model_copy(update=update)
                decision = _decision_of(name, after)
                _annotate_node_span(span, decision)
                self._d.store.record_step(
                    run_id=state.run_id,
                    step_index=state.step_count,
                    node=name.value,
                    entered_at=entered_at,
                    state_before=state.model_dump(mode="json"),
                    state_after=after.model_dump(mode="json"),
                    decision=decision,
                )
            return update

        return wrapped

    async def _call(
        self,
        state: ClaimState,
        *,
        node: Node,
        system: str,
        user: str,
        output_model: type[T],
        effort: str,
    ) -> CallOutcome:
        """One logical LLM call: the attempt plus at most ``max_retries_per_call``
        retries, each counted as a call and charged to the budget, and each
        allowed only while the ceilings still permit another call."""
        limits = self._d.limits
        calls, retries = state.llm_calls, state.retry_count
        cost, max_cost = state.cost_usd, state.max_call_cost_usd
        tokens_in, tokens_out = state.input_tokens, state.output_tokens
        llm = self._d.llm_for(state.run_id)
        attempt = 0
        parsed: BaseModel | None = None
        failure: LLMFailure | None = None
        while True:
            attempt += 1
            calls += 1
            try:
                result = await self._traced_parse(
                    llm,
                    run_id=state.run_id,
                    attempt=attempt,
                    node=node.value,
                    system=system,
                    user=user,
                    output_model=output_model,
                    effort=effort,
                )
            except (ProviderCallError, AllProvidersExhaustedError, ValidationError) as exc:
                can_retry = attempt <= limits.max_retries_per_call and (
                    may_call_llm(
                        llm_calls=calls, cost_usd=cost, max_call_cost_usd=max_cost, limits=limits
                    )
                    is None
                )
                if can_retry:
                    retries += 1
                    continue
                failure = LLMFailure(
                    node=node.value,
                    kind=_failure_kind(exc),
                    detail=str(exc)[:500] or type(exc).__name__,
                )
                break
            cost += result.cost_usd
            max_cost = max(max_cost, result.cost_usd)
            tokens_in += result.input_tokens
            tokens_out += result.output_tokens
            parsed = result.parsed
            break
        return CallOutcome(
            parsed=parsed,
            failure=failure,
            counters={
                "llm_calls": calls,
                "retry_count": retries,
                "cost_usd": cost,
                "max_call_cost_usd": max_cost,
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
            },
        )

    async def _traced_parse(
        self,
        llm: LLMClient,
        *,
        run_id: str,
        attempt: int,
        node: str,
        system: str,
        user: str,
        output_model: type[T],
        effort: str,
    ) -> LLMResult[T]:
        """One attempt, as an `llm.call` span with tokens, cost and stop reason."""
        with tracer().start_as_current_span(
            "llm.call",
            kind=SpanKind.CLIENT,
            attributes={
                "claimguard.run_id": run_id,
                "claimguard.node": node,
                "claimguard.attempt": attempt,
            },
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                result = await llm.parse(
                    node=node, system=system, user=user, output_model=output_model, effort=effort
                )
            except Exception as exc:
                mark_error(span, exc)
                raise
            span.set_attributes(
                {
                    "gen_ai.system": result.provider,
                    "gen_ai.response.model": result.model,
                    "gen_ai.usage.input_tokens": result.input_tokens,
                    "gen_ai.usage.output_tokens": result.output_tokens,
                    "gen_ai.response.finish_reasons": [result.stop_reason],
                    "claimguard.cost_usd": result.cost_usd,
                    "claimguard.cost_priced": result.cost_priced,
                    "claimguard.latency_ms": result.latency_ms,
                }
            )
            return result

    # --- agents -----------------------------------------------------------

    async def extractor(self, state: ClaimState) -> Update:
        claim = state.input
        out = await self._call(
            state,
            node=Node.EXTRACTOR,
            system=prompts.EXTRACTOR_SYSTEM,
            user=prompts.extractor_user(claim),
            output_model=ExtractorOutput,
            effort=self._d.efforts.extractor,
        )
        if out.failure is not None:
            return {**out.counters, "llm_failure": out.failure}
        assert isinstance(out.parsed, ExtractorOutput)
        # Identifiers come from the claim form, not the model: a model that
        # mistypes a policy number must not send the Investigator to the
        # wrong policy.
        extraction = out.parsed.model_copy(
            update={
                "claim_id": claim.claim_id,
                "policy_number": claim.policy_number,
                "claimant_id": claim.claimant_id,
            }
        )
        return {**out.counters, "extractor": extraction}

    async def _facts(
        self, state: ClaimState, extraction: ExtractorOutput
    ) -> tuple[PolicyRecord | None, list[PriorClaim], InvestigatorOutput]:
        """Everything checkable against the system of record, computed in code."""
        claims = self._d.claims
        try:
            policy: PolicyRecord | None = await claims.get_policy(extraction.policy_number)
        except NotFoundError:
            policy = None
        try:
            priors = await claims.get_prior_claims(extraction.claimant_id)
        except NotFoundError:
            priors = []
        bucket = (await claims.get_repair_cost_benchmarks())[extraction.damage_category]
        damage = extraction.damage_estimate_usd

        if policy is None:
            policy_check = PolicyCheck(
                policy_active=False, within_coverage_limit=False, coverage_limit_usd=0.0
            )
        else:
            in_period = extraction.incident_date is None or (
                policy.effective_date <= extraction.incident_date <= policy.expiration_date
            )
            claimant = state.input.claimant_name
            policy_check = PolicyCheck(
                policy_active=policy.active and in_period,
                within_coverage_limit=damage <= policy.coverage_limit_usd,
                coverage_limit_usd=policy.coverage_limit_usd,
                claimant_is_policyholder=(
                    None if not claimant else _same_name(claimant, policy.holder_name)
                ),
            )
        facts = InvestigatorOutput(
            claim_id=extraction.claim_id,
            policy_check=policy_check,
            # Placeholders until the model's judgment is merged in below.
            prior_claims_check=PriorClaimsCheck(prior_claim_count=len(priors), flagged=False),
            repair_cost_assessment=RepairCostAssessment(
                benchmark_low_usd=bucket.low_usd,
                benchmark_high_usd=bucket.high_usd,
                reported_damage_usd=damage,
                within_tolerance=bucket.low_usd <= damage <= bucket.high_usd,
                repair_estimate_on_file=any(
                    d.doc_type == DocumentType.REPAIR_ESTIMATE for d in state.input.documents
                ),
            ),
            summary="pending",
        )
        return policy, priors, facts

    async def investigator(self, state: ClaimState) -> Update:
        if state.extractor is None:  # pragma: no cover - routing guarantees it
            raise RuntimeError("investigator reached without an extraction")
        policy, priors, facts = await self._facts(state, state.extractor)
        send_back = (
            state.reviewer
            if state.reviewer is not None and state.reviewer.decision == ReviewDecision.SEND_BACK
            else None
        )
        out = await self._call(
            state,
            node=Node.INVESTIGATOR,
            system=prompts.INVESTIGATOR_SYSTEM,
            user=prompts.investigator_user(
                claim=state.input,
                extraction=state.extractor,
                facts=facts,
                prior_claims=priors,
                send_back=send_back,
            ),
            output_model=InvestigatorJudgment,
            effort=self._d.efforts.investigator,
        )
        base: Update = {**out.counters, "policy": policy, "prior_claims": priors}
        if out.failure is not None:
            return {**base, "llm_failure": out.failure}
        assert isinstance(out.parsed, InvestigatorJudgment)
        judgment = out.parsed
        investigation = facts.model_copy(
            update={
                "prior_claims_check": PriorClaimsCheck(
                    prior_claim_count=len(priors),
                    flagged=judgment.prior_claims_flagged,
                    flag_reason=judgment.prior_claims_flag_reason,
                ),
                "summary": judgment.summary,
            }
        )
        return {**base, "investigator": investigation}

    async def reviewer(self, state: ClaimState) -> Update:
        if state.extractor is None or state.investigator is None:  # pragma: no cover
            raise RuntimeError("reviewer reached without an extraction and an investigation")
        out = await self._call(
            state,
            node=Node.REVIEWER,
            system=prompts.REVIEWER_SYSTEM,
            user=prompts.reviewer_user(
                claim=state.input,
                extraction=state.extractor,
                investigation=state.investigator,
                policy=state.policy,
                max_payable_usd=payout_cap_usd(state),
                send_back_count=state.send_back_count,
            ),
            output_model=ReviewerOutput,
            effort=self._d.efforts.reviewer,
        )
        if out.failure is not None:
            return {**out.counters, "llm_failure": out.failure}
        assert isinstance(out.parsed, ReviewerOutput)
        review = out.parsed.model_copy(update={"claim_id": state.input.claim_id})
        update: Update = {**out.counters, "reviewer": review, "payout_capped_from_usd": None}
        cap = payout_cap_usd(state)
        asked = review.recommended_payout_usd
        if asked is not None and asked > cap:
            # A recommendation is model output, and model output can be talked
            # into anything by text in a claim document. The policy's terms
            # are facts: the payout never goes above them.
            update["reviewer"] = review.model_copy(update={"recommended_payout_usd": cap})
            update["payout_capped_from_usd"] = asked
        if review.decision == ReviewDecision.SEND_BACK:
            update["send_back_count"] = state.send_back_count + 1
        return update

    # --- human gate and the write ----------------------------------------

    async def human_gate(self, state: ClaimState) -> Update:
        # Nothing may happen before interrupt(): on resume LangGraph re-runs
        # this node from the top, so any side effect here would happen twice.
        resumed = interrupt(
            {
                "run_id": state.run_id,
                "claim_id": state.input.claim_id,
                "recommendation": (
                    state.reviewer.model_dump(mode="json") if state.reviewer else None
                ),
            }
        )
        return {"gate": GateDecision.model_validate(resumed)}

    async def writeback(self, state: ClaimState) -> Update:
        gate = state.gate
        if gate is None:  # pragma: no cover - routing guarantees it
            raise RuntimeError("writeback reached without a gate decision")
        payout: float | None = None
        if gate.decision == ApprovalDecision.APPROVE:
            payout = (
                gate.payout_usd
                if gate.payout_usd is not None
                else (state.reviewer.recommended_payout_usd if state.reviewer else None)
            )
        try:
            await self._d.claims.submit_decision(
                state.input.claim_id,
                run_id=state.run_id,
                decision=gate.decision,
                approval_id=gate.approval_id,
                payout_usd=payout,
                actor=gate.actor,
            )
        except DecisionRejectedError as exc:
            if exc.status_code != 403:
                raise
            # The system of record refused the token. The graph never retries
            # a refused write and never treats it as done.
            return {
                "status": RunStatus.GATE_VIOLATION,
                "terminal_reason": TerminalReason.GATE_VIOLATION,
            }
        approved = gate.decision == ApprovalDecision.APPROVE
        return {
            "decision_written": True,
            "status": RunStatus.COMPLETED if approved else RunStatus.REJECTED,
            "terminal_reason": TerminalReason.COMPLETED if approved else TerminalReason.REJECTED,
        }

    async def terminate(self, state: ClaimState) -> Update:
        """Record why the run ends in manual review: a guard, an LLM failure,
        or the Reviewer escalating it.

        Asks the Supervisor the same question the routing edge asked, so the
        recorded reason is by construction the reason the run was routed here.
        Not counted as a step: it does no work, it only closes the run.
        """
        decided = route(state, self._d.limits)
        if decided.to is not Node.TERMINATE or decided.reason is None:  # pragma: no cover
            raise RuntimeError(f"terminate reached but the supervisor routes to {decided.to}")
        update: Update = {
            "status": RunStatus.NEEDS_MANUAL_REVIEW,
            "terminal_reason": decided.reason,
            "node_path": [*state.node_path, Node.TERMINATE.value],
        }
        after = state.model_copy(update=update)
        with _node_span(Node.TERMINATE, state) as span:
            span.set_attribute("claimguard.terminal_reason", decided.reason.value)
        self._d.store.record_step(
            run_id=state.run_id,
            step_index=state.step_count,
            node=Node.TERMINATE.value,
            entered_at=datetime.now(UTC).isoformat(),
            state_before=state.model_dump(mode="json"),
            state_after=after.model_dump(mode="json"),
            decision={"terminal_reason": decided.reason.value},
        )
        return update


def _decision_of(node: Node, state: ClaimState) -> dict[str, object] | None:
    """What a step decided, for the audit log's ``decision_json`` column."""
    if state.llm_failure is not None and node in (
        Node.EXTRACTOR,
        Node.INVESTIGATOR,
        Node.REVIEWER,
    ):
        return {"llm_failure": state.llm_failure.model_dump(mode="json")}
    value: BaseModel | None = {
        Node.EXTRACTOR: state.extractor,
        Node.INVESTIGATOR: state.investigator,
        Node.REVIEWER: state.reviewer,
    }.get(node)
    if value is not None:
        decision: dict[str, object] = value.model_dump(mode="json")
        if node is Node.REVIEWER and state.payout_capped_from_usd is not None:
            decision["payout_capped_from_usd"] = state.payout_capped_from_usd
        return decision
    if node is Node.HUMAN_GATE and state.gate is not None:
        return {"decision": state.gate.decision.value, "actor": state.gate.actor}
    if node is Node.WRITEBACK:
        return {
            "decision_written": state.decision_written,
            "status": state.status.value,
        }
    return None


@contextmanager
def _node_span(node: Node, state: ClaimState) -> Iterator[Span]:
    """`graph.node.<name>`. A pause at the human gate raises LangGraph's
    interrupt: that is the gate working, so it is noted, not marked an error."""
    with tracer().start_as_current_span(
        f"graph.node.{node.value}",
        attributes={
            "claimguard.run_id": state.run_id,
            "claimguard.node": node.value,
            "claimguard.step_index": state.step_count,
        },
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except GraphInterrupt:
            span.set_attribute("claimguard.parked_at_gate", True)
            raise
        except Exception as exc:
            mark_error(span, exc)
            raise


def _annotate_node_span(span: Span, decision: dict[str, object] | None) -> None:
    """What the step decided, in a form Jaeger can search on."""
    if not decision:
        return
    failure = decision.get("llm_failure")
    if isinstance(failure, dict):
        span.set_attribute("claimguard.llm_failure", str(failure.get("kind")))
    for key in ("decision", "send_back_reason", "escalation_reason", "status", "damage_category"):
        value = decision.get(key)
        if isinstance(value, str | bool | int | float):
            span.set_attribute(f"claimguard.{key}", value)
