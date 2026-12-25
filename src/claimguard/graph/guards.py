"""Ceilings, enforced in code before every hop (ADR-0005).

Pure functions over the state's counters and a ``Limits`` value. No I/O, no
LLM, nothing a model's output can talk its way around: the only inputs are
integers and floats the nodes maintain.
"""

from __future__ import annotations

from dataclasses import dataclass

from claimguard.config import Settings
from claimguard.graph.state import ClaimState
from claimguard.schemas.state import TerminalReason


@dataclass(frozen=True)
class Limits:
    max_steps: int
    max_llm_calls: int
    budget_usd: float
    max_send_backs: int
    max_retries_per_call: int

    @classmethod
    def from_settings(cls, settings: Settings) -> Limits:
        return cls(
            max_steps=settings.max_steps,
            max_llm_calls=settings.max_llm_calls,
            budget_usd=settings.budget_usd,
            max_send_backs=settings.max_send_backs,
            max_retries_per_call=settings.max_retries_per_call,
        )


def may_call_llm(
    *, llm_calls: int, cost_usd: float, max_call_cost_usd: float, limits: Limits
) -> TerminalReason | None:
    """Why one more LLM call is not allowed, or None if it is.

    The budget check is "would the next call, estimated at the most expensive
    call so far, take spend over the ceiling?". Spend can therefore exceed the
    ceiling by at most the amount one call costs more than the estimate: the
    "ceiling + one call" guarantee in docs/guarantees.md.
    """
    if llm_calls >= limits.max_llm_calls:
        return TerminalReason.LLM_CALL_CEILING
    if cost_usd + max_call_cost_usd > limits.budget_usd:
        return TerminalReason.BUDGET_EXCEEDED
    return None


def check_before_hop(
    state: ClaimState, limits: Limits, *, calls_llm: bool
) -> TerminalReason | None:
    """The guard every routing function runs before sending the run anywhere.

    The step ceiling applies to every hop. The LLM-call and budget ceilings
    apply only to hops into a node that calls the model: the human gate and
    the write to the claims system cost nothing, and stopping a run that
    already has a recommendation would only lose it.
    """
    if state.step_count >= limits.max_steps:
        return TerminalReason.STEP_CEILING
    if calls_llm:
        return may_call_llm(
            llm_calls=state.llm_calls,
            cost_usd=state.cost_usd,
            max_call_cost_usd=state.max_call_cost_usd,
            limits=limits,
        )
    return None


def loop_guard_tripped(state: ClaimState, limits: Limits) -> bool:
    """True once the Reviewer has sent the claim back more than allowed."""
    return state.send_back_count > limits.max_send_backs
