"""Deterministic replay: what a replay must reproduce, and how it is compared.

A replay is a new run served the source run's recorded LLM responses in order
(``ReplayClient``), from the start or forked from the source's checkpoint
after step N. It must reach the same place by the same path.

A replay stops at the human gate. A human's decision is not an LLM call and
cannot be replayed, and replaying writeback would write a second decision to
the system of record. So for a source that went through the gate, the replay
is compared with the source *as it stood when it parked*: the path up to the
gate, ``awaiting_approval``, the Reviewer's recommendation, and the same LLM
calls and cost (the gate and writeback make none).
"""

from __future__ import annotations

import math

from pydantic import BaseModel

from claimguard.graph.supervisor import Node
from claimguard.schemas.state import RunStatus, TerminalReason
from claimguard.store.runs import RunRecord


class ReplayError(ValueError):
    """The replay can't be started as asked (unknown step, past the gate, a run still running)."""


class Expectation(BaseModel):
    """What a faithful replay of a source run must end with."""

    node_path: list[str]
    status: RunStatus
    terminal_reason: TerminalReason | None
    recommendation: str | None
    step_count: int
    llm_calls: int
    cost_usd: float


class ReplayResult(BaseModel):
    source_run_id: str
    replay_run_id: str
    from_step: int
    identical: bool
    differences: list[str]
    """One line per field that differs: ``field: expected X, replay got Y``."""
    expected: Expectation
    replay: Expectation


def _gate_index(node_path: list[str]) -> int | None:
    try:
        return node_path.index(Node.HUMAN_GATE.value)
    except ValueError:
        return None


def expectation_of(source: RunRecord) -> Expectation:
    """The source as a replay can reproduce it: up to the gate if it passed it."""
    gate = _gate_index(source.node_path)
    if gate is None:
        return Expectation(
            node_path=source.node_path,
            status=source.status,
            terminal_reason=source.terminal_reason,
            recommendation=source.recommendation,
            step_count=source.step_count,
            llm_calls=source.llm_calls,
            cost_usd=source.cost_usd,
        )
    return Expectation(
        node_path=source.node_path[:gate],
        status=RunStatus.AWAITING_APPROVAL,
        terminal_reason=None,
        recommendation=source.recommendation,
        step_count=gate,
        llm_calls=source.llm_calls,
        cost_usd=source.cost_usd,
    )


def as_reached(replay: RunRecord) -> Expectation:
    return Expectation(
        node_path=replay.node_path,
        status=replay.status,
        terminal_reason=replay.terminal_reason,
        recommendation=replay.recommendation,
        step_count=replay.step_count,
        llm_calls=replay.llm_calls,
        cost_usd=replay.cost_usd,
    )


def compare(expected: Expectation, got: Expectation) -> list[str]:
    differences: list[str] = []
    for field in Expectation.model_fields:
        want, have = getattr(expected, field), getattr(got, field)
        same = (
            math.isclose(want, have, rel_tol=1e-9, abs_tol=1e-12)
            if field == "cost_usd"
            else want == have
        )
        if not same:
            differences.append(f"{field}: expected {want!r}, replay got {have!r}")
    return differences
