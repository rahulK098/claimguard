"""One run as a single JSON document: the run row, every step, every LLM call
and every approval, read from SQLite.

This is the audit record: it works with Jaeger down, and it is what goes in
`traces/`. Jaeger shows the same run as a span tree; the `jaeger_url` here
links the two through the trace id stored on the run row.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from claimguard.store.runs import RunStore

FORMAT = "claimguard.trace/v1"


class TraceDocument(BaseModel):
    format: str = FORMAT
    exported_at: str
    run: dict[str, Any] = Field(description="The `runs` row.")
    jaeger_url: str | None = Field(
        description="The same run as a span tree in Jaeger, if it was exported there."
    )
    steps: list[dict[str, Any]] = Field(
        description="Every step: state before and after, and what the step decided."
    )
    llm_calls: list[dict[str, Any]] = Field(
        description="Every LLM attempt, failed ones included: request, response, tokens, cost."
    )
    approvals: list[dict[str, Any]] = Field(description="Every approval token minted.")
    decision_of_record: dict[str, Any] | None = Field(
        default=None, description="What the claims system holds, when exported through the API."
    )


def _loads(text: str | None) -> Any:
    return json.loads(text) if text else None


def export_trace(
    conn: sqlite3.Connection, run_id: str, *, jaeger_ui_url: str | None
) -> TraceDocument | None:
    store = RunStore(conn)
    run = store.get_run(run_id)
    if run is None:
        return None
    steps = [
        {
            "step_index": s.step_index,
            "node": s.node,
            "entered_at": s.entered_at,
            "exited_at": s.exited_at,
            "decision": s.decision,
            "state_before": s.state_before,
            "state_after": s.state_after,
        }
        for s in store.get_steps(run_id)
    ]
    llm_calls = [
        {
            "call_index": r[0],
            "node": r[1],
            "provider": r[2],
            "model": r[3],
            "request": _loads(r[4]),
            "response": _loads(r[5]),
            "input_tokens": r[6],
            "output_tokens": r[7],
            "cost_usd": r[8],
            "cost_priced": bool(r[9]),
            "stop_reason": r[10],
            "latency_ms": r[11],
            "error": r[12],
        }
        for r in conn.execute(
            "SELECT call_index, node, provider, model, request_json, response_json, "
            "input_tokens, output_tokens, cost_usd, cost_priced, stop_reason, latency_ms, error "
            "FROM llm_calls WHERE run_id = ? ORDER BY call_index",
            (run_id,),
        ).fetchall()
    ]
    approvals = [
        {"approval_id": r[0], "decision": r[1], "actor": r[2], "created_at": r[3]}
        for r in conn.execute(
            "SELECT approval_id, decision, actor, created_at FROM approvals "
            "WHERE run_id = ? ORDER BY created_at",
            (run_id,),
        ).fetchall()
    ]
    jaeger_url = (
        f"{jaeger_ui_url.rstrip('/')}/trace/{run.trace_id}"
        if jaeger_ui_url and run.trace_id
        else None
    )
    return TraceDocument(
        exported_at=datetime.now(UTC).isoformat(),
        run={
            "run_id": run.run_id,
            "claim_id": run.claim_id,
            "status": run.status.value,
            "terminal_reason": run.terminal_reason.value if run.terminal_reason else None,
            "recommendation": run.recommendation,
            "ground_truth": run.ground_truth,
            "step_count": run.step_count,
            "llm_calls": run.llm_calls,
            "cost_usd": run.cost_usd,
            "input_tokens": run.input_tokens,
            "output_tokens": run.output_tokens,
            "node_path": run.node_path,
            "started_at": run.started_at,
            "ended_at": run.ended_at,
            "error": run.error,
            "trace_id": run.trace_id,
        },
        jaeger_url=jaeger_url,
        steps=steps,
        llm_calls=llm_calls,
        approvals=approvals,
    )
