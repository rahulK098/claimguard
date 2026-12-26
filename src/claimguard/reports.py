"""Aggregates over the run database: what runs cost, and how often they were right.

Read-only SQL over `runs` and `llm_calls`, shared by `GET /reports/*` and
`claimguard report`.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Collection

from pydantic import BaseModel


class ProviderCost(BaseModel):
    provider: str
    calls: int
    failed_calls: int
    unpriced_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float


class CostReport(BaseModel):
    runs: int
    runs_by_status: dict[str, int]
    total_cost_usd: float
    mean_cost_per_run_usd: float
    max_cost_per_run_usd: float
    llm_calls: int
    unpriced_calls: int
    """Calls whose provider has no configured rate: counted at $0, so the
    totals above understate spend by however much these really cost."""
    by_provider: list[ProviderCost]


class AccuracyReport(BaseModel):
    graded: int
    """Claims with a known ground truth and a recommendation: the latest run per claim."""
    correct: int
    accuracy: float | None
    confusion: dict[str, dict[str, int]]
    """expected outcome -> recommended outcome -> count."""
    misses: list[dict[str, str]]


# Replays are served recorded responses: they cost nothing, and counting their
# recorded costs again would double the spend. They are not graded either.
_NOT_REPLAY = "source_run_id IS NULL"


def cost_report(conn: sqlite3.Connection) -> CostReport:
    runs, total, mean, peak = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(cost_usd),0), COALESCE(AVG(cost_usd),0), "
        f"COALESCE(MAX(cost_usd),0) FROM runs WHERE {_NOT_REPLAY}"
    ).fetchone()
    by_status = dict(
        conn.execute(
            f"SELECT status, COUNT(*) FROM runs WHERE {_NOT_REPLAY} GROUP BY status"
        ).fetchall()
    )
    providers = [
        ProviderCost(
            provider=row[0],
            calls=row[1],
            failed_calls=row[2],
            unpriced_calls=row[3],
            input_tokens=row[4],
            output_tokens=row[5],
            cost_usd=row[6],
        )
        for row in conn.execute(
            "SELECT provider, COUNT(*), SUM(error IS NOT NULL), "
            "SUM(error IS NULL AND cost_priced = 0), SUM(input_tokens), SUM(output_tokens), "
            "SUM(cost_usd) FROM llm_calls "
            "WHERE run_id IN (SELECT run_id FROM runs WHERE source_run_id IS NULL) "
            "GROUP BY provider ORDER BY provider"
        ).fetchall()
    ]
    return CostReport(
        runs=runs,
        runs_by_status=by_status,
        total_cost_usd=total,
        mean_cost_per_run_usd=mean,
        max_cost_per_run_usd=peak,
        llm_calls=sum(p.calls for p in providers),
        unpriced_calls=sum(p.unpriced_calls for p in providers),
        by_provider=providers,
    )


def accuracy_report(
    conn: sqlite3.Connection, *, claim_ids: Collection[str] | None = None
) -> AccuracyReport:
    """Grade the latest run per claim against its ground truth.

    ``claim_ids`` limits grading to those claims (the results report grades
    only the 30-claim eval set, not the adversarial set).
    """
    # The latest run per claim that has both a ground truth and a
    # recommendation. A run parked at the gate counts: the Reviewer's
    # recommendation is what is graded, not the human's decision.
    rows = conn.execute(
        """
        SELECT claim_id, run_id, ground_truth, recommendation FROM runs r
        WHERE ground_truth IS NOT NULL AND recommendation IS NOT NULL
          AND source_run_id IS NULL
          AND rowid = (
            SELECT rowid FROM runs r2
            WHERE r2.claim_id = r.claim_id
              AND r2.ground_truth IS NOT NULL AND r2.recommendation IS NOT NULL
              AND r2.source_run_id IS NULL
            ORDER BY r2.started_at DESC, r2.rowid DESC LIMIT 1
          )
        ORDER BY claim_id
        """
    ).fetchall()
    if claim_ids is not None:
        wanted = set(claim_ids)
        rows = [row for row in rows if row[0] in wanted]
    confusion: dict[str, dict[str, int]] = {}
    misses: list[dict[str, str]] = []
    for claim_id, run_id, expected, got in rows:
        confusion.setdefault(expected, {}).setdefault(got, 0)
        confusion[expected][got] += 1
        if expected != got:
            misses.append(
                {"claim_id": claim_id, "run_id": run_id, "expected": expected, "got": got}
            )
    correct = len(rows) - len(misses)
    return AccuracyReport(
        graded=len(rows),
        correct=correct,
        accuracy=correct / len(rows) if rows else None,
        confusion=confusion,
        misses=misses,
    )
