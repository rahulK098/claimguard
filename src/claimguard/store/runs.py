"""Repositories for the `runs`, `steps` and `approvals` tables.

`runs` is one row per claim run: its lifecycle status and the counters the
guards enforce. `steps` is the audit log: one row per node execution, with
the state before and after and the node's decision. Spans (Phase 6) are for
looking at a run; this table is what a run is reconstructed and audited
from. `approvals` records every human decision and the token minted for it.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from claimguard.schemas.approval import ApprovalToken
from claimguard.schemas.state import RunStatus, TerminalReason


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    claim_id: str
    status: RunStatus
    terminal_reason: TerminalReason | None
    step_count: int
    llm_calls: int
    cost_usd: float
    input_tokens: int
    output_tokens: int
    node_path: list[str]
    recommendation: str | None
    started_at: str
    ended_at: str | None
    ground_truth: str | None = None
    error: str | None = None
    trace_id: str | None = None
    source_run_id: str | None = None
    """Set on a replay: the run whose recorded LLM calls it was served."""


@dataclass(frozen=True)
class StepRecord:
    run_id: str
    step_index: int
    node: str
    entered_at: str
    exited_at: str | None
    state_before: dict[str, object]
    state_after: dict[str, object]
    decision: dict[str, object] | None


_RUN_COLUMNS = (
    "run_id, claim_id, status, terminal_reason, step_count, llm_calls, cost_usd, "
    "input_tokens, output_tokens, node_path_json, recommendation, started_at, ended_at, "
    "ground_truth, error, trace_id, source_run_id"
)


def _run_record(row: Any) -> RunRecord:  # a sqlite3 row; columns as in _RUN_COLUMNS
    return RunRecord(
        run_id=row[0],
        claim_id=row[1],
        status=RunStatus(row[2]),
        terminal_reason=TerminalReason(row[3]) if row[3] else None,
        step_count=row[4],
        llm_calls=row[5],
        cost_usd=row[6],
        input_tokens=row[7],
        output_tokens=row[8],
        node_path=json.loads(row[9]),
        recommendation=row[10],
        started_at=row[11],
        ended_at=row[12],
        ground_truth=row[13],
        error=row[14],
        trace_id=row[15],
        source_run_id=row[16],
    )


class RunStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    # --- runs ------------------------------------------------------------

    def create_run(
        self,
        *,
        run_id: str,
        claim_id: str,
        ground_truth: str | None = None,
        source_run_id: str | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO runs (run_id, claim_id, started_at, status, ground_truth, source_run_id) "
            "VALUES (?,?,?,?,?,?)",
            (run_id, claim_id, _now(), RunStatus.RUNNING.value, ground_truth, source_run_id),
        )
        self._conn.commit()

    def update_run(
        self,
        run_id: str,
        *,
        status: RunStatus,
        terminal_reason: TerminalReason | None,
        step_count: int,
        llm_calls: int,
        cost_usd: float,
        input_tokens: int,
        output_tokens: int,
        node_path: list[str],
        recommendation: str | None,
    ) -> None:
        terminal = status not in (RunStatus.RUNNING, RunStatus.AWAITING_APPROVAL)
        self._conn.execute(
            "UPDATE runs SET status=?, terminal_reason=?, step_count=?, llm_calls=?, cost_usd=?, "
            "input_tokens=?, output_tokens=?, node_path_json=?, recommendation=?, "
            "ended_at=? WHERE run_id=?",
            (
                status.value,
                terminal_reason.value if terminal_reason else None,
                step_count,
                llm_calls,
                cost_usd,
                input_tokens,
                output_tokens,
                json.dumps(node_path),
                recommendation,
                _now() if terminal else None,
                run_id,
            ),
        )
        self._conn.commit()

    def set_trace(self, run_id: str, trace_id: str, span_id: str) -> None:
        """The run's OpenTelemetry trace, and its root span (the resume's parent)."""
        self._conn.execute(
            "UPDATE runs SET trace_id=?, span_id=? WHERE run_id=?", (trace_id, span_id, run_id)
        )
        self._conn.commit()

    def get_trace_parent(self, run_id: str) -> tuple[str, str] | None:
        row = self._conn.execute(
            "SELECT trace_id, span_id FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None or row[0] is None or row[1] is None:
            return None
        return str(row[0]), str(row[1])

    def mark_error(self, run_id: str, error: str) -> None:
        """End a run that raised instead of reaching a defined terminal state.

        Every run still ends somewhere a human will look: manual review, with
        the error kept on the row.
        """
        self._conn.execute(
            "UPDATE runs SET status=?, terminal_reason=?, error=?, ended_at=? WHERE run_id=?",
            (
                RunStatus.NEEDS_MANUAL_REVIEW.value,
                TerminalReason.ERROR.value,
                error,
                _now(),
                run_id,
            ),
        )
        self._conn.commit()

    def get_run(self, run_id: str) -> RunRecord | None:
        row = self._conn.execute(
            f"SELECT {_RUN_COLUMNS} FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return _run_record(row) if row is not None else None

    def list_runs(
        self,
        *,
        claim_id: str | None = None,
        status: RunStatus | None = None,
        limit: int = 100,
        include_replays: bool = False,
    ) -> list[RunRecord]:
        """Newest first. Replays are verification runs, so they are left out
        unless asked for: a replay is never the claim's run of record."""
        where: list[str] = [] if include_replays else ["source_run_id IS NULL"]
        params: list[object] = []
        if claim_id is not None:
            where.append("claim_id = ?")
            params.append(claim_id)
        if status is not None:
            where.append("status = ?")
            params.append(status.value)
        clause = f"WHERE {' AND '.join(where)} " if where else ""
        rows = self._conn.execute(
            f"SELECT {_RUN_COLUMNS} FROM runs {clause}ORDER BY started_at DESC, rowid DESC LIMIT ?",
            (*params, limit),
        ).fetchall()
        return [_run_record(r) for r in rows]

    def latest_run(self, claim_id: str, *, status: RunStatus | None = None) -> RunRecord | None:
        runs = self.list_runs(claim_id=claim_id, status=status, limit=1)
        return runs[0] if runs else None

    # --- steps -----------------------------------------------------------

    def record_step(
        self,
        *,
        run_id: str,
        step_index: int,
        node: str,
        entered_at: str,
        state_before: dict[str, object],
        state_after: dict[str, object],
        decision: dict[str, object] | None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO steps (run_id, step_index, node, entered_at, exited_at, "
            "state_before_json, state_after_json, decision_json) VALUES (?,?,?,?,?,?,?,?)",
            (
                run_id,
                step_index,
                node,
                entered_at,
                _now(),
                json.dumps(state_before),
                json.dumps(state_after),
                json.dumps(decision) if decision is not None else None,
            ),
        )
        self._conn.commit()

    def get_steps(self, run_id: str) -> list[StepRecord]:
        rows = self._conn.execute(
            "SELECT run_id, step_index, node, entered_at, exited_at, state_before_json, "
            "state_after_json, decision_json FROM steps WHERE run_id = ? ORDER BY step_index",
            (run_id,),
        ).fetchall()
        return [
            StepRecord(
                run_id=r[0],
                step_index=r[1],
                node=r[2],
                entered_at=r[3],
                exited_at=r[4],
                state_before=json.loads(r[5]),
                state_after=json.loads(r[6]),
                decision=json.loads(r[7]) if r[7] is not None else None,
            )
            for r in rows
        ]

    # --- approvals -------------------------------------------------------

    def record_approval(self, token: ApprovalToken) -> None:
        self._conn.execute(
            "INSERT INTO approvals (approval_id, run_id, claim_id, decision, actor, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (
                token.approval_id,
                token.run_id,
                token.claim_id,
                token.decision.value,
                token.actor,
                token.created_at.isoformat(),
            ),
        )
        self._conn.commit()

    def count_approvals(self, run_id: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) FROM approvals WHERE run_id = ?", (run_id,)
        ).fetchone()
        return int(row[0])
