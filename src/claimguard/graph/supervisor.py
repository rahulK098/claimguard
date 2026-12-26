"""The Supervisor: deterministic routing between agents (ADR-0004).

There is no LLM in the routing path. Each function reads only typed fields
(the Reviewer's ``decision`` enum, a failure marker, counters) and the guards,
and returns where the run goes next. The graph's conditional edges call these
functions, and the ``terminate`` node calls ``route`` again to learn *why* it
was reached, so the routing decision and the recorded terminal reason can
never disagree.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from claimguard.graph.guards import Limits, check_before_hop, loop_guard_tripped
from claimguard.graph.state import ClaimState
from claimguard.schemas.handoffs import ReviewDecision
from claimguard.schemas.state import TerminalReason


class Node(StrEnum):
    EXTRACTOR = "extractor"
    INVESTIGATOR = "investigator"
    REVIEWER = "reviewer"
    HUMAN_GATE = "human_gate"
    WRITEBACK = "writeback"
    TERMINATE = "terminate"


LLM_NODES = frozenset({Node.EXTRACTOR, Node.INVESTIGATOR, Node.REVIEWER})


@dataclass(frozen=True)
class Route:
    to: Node
    reason: TerminalReason | None = None


def _terminate(reason: TerminalReason) -> Route:
    return Route(Node.TERMINATE, reason)


def _guarded(target: Node, state: ClaimState, limits: Limits) -> Route:
    reason = check_before_hop(state, limits, calls_llm=target in LLM_NODES)
    return _terminate(reason) if reason is not None else Route(target)


def route_after_extractor(state: ClaimState, limits: Limits) -> Route:
    if state.llm_failure is not None:
        return _terminate(TerminalReason.LLM_FAILURE)
    return _guarded(Node.INVESTIGATOR, state, limits)


def route_after_investigator(state: ClaimState, limits: Limits) -> Route:
    if state.llm_failure is not None:
        return _terminate(TerminalReason.LLM_FAILURE)
    return _guarded(Node.REVIEWER, state, limits)


def route_after_reviewer(state: ClaimState, limits: Limits) -> Route:
    if state.llm_failure is not None:
        return _terminate(TerminalReason.LLM_FAILURE)
    if state.reviewer is None:  # pragma: no cover - the node always sets one or the other
        raise RuntimeError("reviewer finished without an output or a failure")
    if state.reviewer.decision == ReviewDecision.ESCALATE:
        return _terminate(TerminalReason.ESCALATED)
    if state.reviewer.decision == ReviewDecision.SEND_BACK:
        if loop_guard_tripped(state, limits):
            return _terminate(TerminalReason.LOOP_GUARD)
        return _guarded(Node.INVESTIGATOR, state, limits)
    return _guarded(Node.HUMAN_GATE, state, limits)


def route_after_gate(state: ClaimState, limits: Limits) -> Route:
    return _guarded(Node.WRITEBACK, state, limits)


_AFTER = {
    Node.EXTRACTOR: route_after_extractor,
    Node.INVESTIGATOR: route_after_investigator,
    Node.REVIEWER: route_after_reviewer,
    Node.HUMAN_GATE: route_after_gate,
}


def route(state: ClaimState, limits: Limits) -> Route:
    """Where the run goes after the node that ran last."""
    last = Node(state.node_path[-1])
    return _AFTER[last](state, limits)
