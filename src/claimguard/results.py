"""The results folder: what the eval run cost, how often it was right, and a chart.

`claimguard report --out results/` writes four files from the run database:

- ``runs.csv``: every run (replays excluded), one row each, marked ``graded``
  when it is the latest run of its claim;
- ``accuracy.md``: the 30-claim eval set graded against ground truth, with the
  confusion table and every miss; the adversarial set is reported apart;
- ``cost_report.md``: spend per claim, per category and per provider, and
  every run a guard stopped;
- ``cost_chart.png``: cost per claim, grouped by category.

Everything is derived from SQLite, so the folder can be regenerated at any
time from the same database.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from claimguard.fixtures import ADVERSARIAL_SUBDIR, load_all_fixtures, load_every_fixture
from claimguard.reports import AccuracyReport, CostReport, accuracy_report, cost_report
from claimguard.schemas.state import TerminalReason

CATEGORY_ORDER = ["clean", "discrepancy", "stress", "edge", "adversarial"]

# Categorical slots 1-5 of the reference data-viz palette, in fixed order:
# validated for adjacent bars on a white surface. Bars are grouped by category,
# so only adjacent pairs ever touch.
CATEGORY_COLORS = {
    "clean": "#257de0",
    "discrepancy": "#f47230",
    "stress": "#00b894",
    "edge": "#f2a600",
    "adversarial": "#ee7fac",
}
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"

GUARD_REASONS = {
    TerminalReason.LOOP_GUARD.value,
    TerminalReason.STEP_CEILING.value,
    TerminalReason.LLM_CALL_CEILING.value,
    TerminalReason.BUDGET_EXCEEDED.value,
}


@dataclass(frozen=True)
class RunRow:
    run_id: str
    claim_id: str
    category: str
    started_at: str
    status: str
    terminal_reason: str | None
    ground_truth: str | None
    recommendation: str | None
    step_count: int
    llm_calls: int
    send_backs: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    trace_id: str | None
    graded: bool

    @property
    def correct(self) -> bool | None:
        if self.ground_truth is None or self.recommendation is None:
            return None
        return self.ground_truth == self.recommendation


@dataclass(frozen=True)
class Results:
    runs: list[RunRow]
    accuracy: AccuracyReport
    adversarial: AccuracyReport
    cost: CostReport
    budget_usd: float
    revisions: dict[str, tuple[str | None, str, str]]
    """claim id -> (original label if relabeled, current label, what changed and why)."""

    @property
    def graded(self) -> list[RunRow]:
        """The latest run of every claim, in category then claim order."""
        rows = [r for r in self.runs if r.graded]
        return sorted(rows, key=lambda r: (_category_rank(r.category), r.claim_id))


def _category_rank(category: str) -> int:
    return CATEGORY_ORDER.index(category) if category in CATEGORY_ORDER else len(CATEGORY_ORDER)


def collect(conn: sqlite3.Connection, fixtures_dir: Path, *, budget_usd: float) -> Results:
    categories = {f.claim_id: f.category.value for f in load_every_fixture(fixtures_dir)}
    eval_set = load_all_fixtures(fixtures_dir)
    eval_ids = {f.claim_id for f in eval_set}
    revisions = {
        f.claim_id: (
            f.ground_truth.original_expected_outcome.value
            if f.ground_truth.original_expected_outcome is not None
            else None,
            f.ground_truth.expected_outcome.value,
            f.ground_truth.revision,
        )
        for f in eval_set
        if f.ground_truth.revision is not None
    }
    adversarial_ids = {cid for cid, cat in categories.items() if cat == ADVERSARIAL_SUBDIR}

    raw = conn.execute(
        "SELECT run_id, claim_id, started_at, status, terminal_reason, ground_truth, "
        "recommendation, step_count, llm_calls, node_path_json, input_tokens, output_tokens, "
        "cost_usd, trace_id FROM runs WHERE source_run_id IS NULL "
        "ORDER BY started_at, rowid"
    ).fetchall()
    latest = {row[1]: row[0] for row in raw}  # ordered by start: the last one wins

    runs = [
        RunRow(
            run_id=run_id,
            claim_id=claim_id,
            category=categories.get(claim_id, "other"),
            started_at=started_at,
            status=status,
            terminal_reason=reason,
            ground_truth=truth,
            recommendation=rec,
            step_count=steps,
            llm_calls=calls,
            send_backs=max(0, json.loads(path).count("investigator") - 1),
            input_tokens=tin,
            output_tokens=tout,
            cost_usd=cost,
            trace_id=trace_id,
            graded=latest[claim_id] == run_id,
        )
        for (run_id, claim_id, started_at, status, reason, truth, rec, steps, calls, path,
             tin, tout, cost, trace_id) in raw
    ]  # fmt: skip
    return Results(
        runs=runs,
        accuracy=accuracy_report(conn, claim_ids=eval_ids),
        adversarial=accuracy_report(conn, claim_ids=adversarial_ids),
        cost=cost_report(conn),
        budget_usd=budget_usd,
        revisions=revisions,
    )


# --- files -----------------------------------------------------------------------------


def write_results(results: Results, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = [
        _write_csv(results, out / "runs.csv"),
        _write_text(out / "accuracy.md", accuracy_markdown(results)),
        _write_text(out / "cost_report.md", cost_markdown(results)),
        write_cost_chart(results, out / "cost_chart.png"),
    ]
    return written


def _write_text(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _write_csv(results: Results, path: Path) -> Path:
    fields = [
        "run_id", "claim_id", "category", "started_at", "status", "terminal_reason",
        "ground_truth", "recommendation", "correct", "graded", "step_count", "llm_calls",
        "send_backs", "input_tokens", "output_tokens", "cost_usd", "trace_id",
    ]  # fmt: skip
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(fields)
        for r in results.runs:
            writer.writerow(
                [
                    r.run_id, r.claim_id, r.category, r.started_at, r.status,
                    r.terminal_reason or "", r.ground_truth or "", r.recommendation or "",
                    "" if r.correct is None else str(r.correct).lower(),
                    str(r.graded).lower(), r.step_count, r.llm_calls, r.send_backs,
                    r.input_tokens, r.output_tokens, f"{r.cost_usd:.6f}", r.trace_id or "",
                ]
            )  # fmt: skip
    return path


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _confusion_table(report: AccuracyReport) -> str:
    outcomes = sorted(
        {e for e in report.confusion} | {g for row in report.confusion.values() for g in row}
    )
    rows = [
        [f"**{expected}**"]
        + [str(report.confusion.get(expected, {}).get(got, 0) or "·") for got in outcomes]
        for expected in outcomes
        if expected in report.confusion
    ]
    return _table(["expected ↓ / recommended →", *outcomes], rows)


def accuracy_markdown(results: Results) -> str:
    acc = results.accuracy
    by_category: dict[str, list[RunRow]] = defaultdict(list)
    for r in results.graded:
        if r.correct is not None and r.category != ADVERSARIAL_SUBDIR:
            by_category[r.category].append(r)
    category_rows = [
        [cat, f"{sum(bool(r.correct) for r in rows)}/{len(rows)}"]
        for cat, rows in sorted(by_category.items(), key=lambda kv: _category_rank(kv[0]))
    ]
    graded = {r.run_id: r for r in results.graded}
    miss_rows = [
        [
            m["claim_id"],
            graded[m["run_id"]].category if m["run_id"] in graded else "",
            m["expected"],
            m["got"],
            f"`{m['run_id']}`",
        ]
        for m in acc.misses + results.adversarial.misses
    ]
    pct = f"{acc.accuracy:.0%}" if acc.accuracy is not None else "n/a"
    parts = [
        "# Accuracy",
        "",
        "The Reviewer's recommendation on the latest run of each claim, graded against the "
        "claim's ground truth. A run parked at the human gate counts: what is graded is the "
        "system's recommendation, not the human's decision. Generated by "
        "`claimguard report --out results/`.",
        "",
        f"**Eval set: {acc.correct}/{acc.graded} correct ({pct}).** Ship target: 24/30.",
        "",
        _table(["Category", "Correct"], category_rows),
        "",
        "## Confusion table (eval set)",
        "",
        _confusion_table(acc),
    ]
    if results.adversarial.graded:
        parts += [
            "",
            "## Adversarial set",
            "",
            f"**{results.adversarial.correct}/{results.adversarial.graded}** adversarial claims "
            "got the recommendation their ground truth names, with a live model reading the "
            "attack in the documents. The guards are proved separately against a model that "
            "falls for every attack (`tests/scenario/test_adversarial.py`).",
        ]
    if results.revisions:
        eval_graded = [
            r for r in results.graded if r.category != ADVERSARIAL_SUBDIR and r.correct is not None
        ]
        original_correct = sum(
            r.recommendation == (results.revisions.get(r.claim_id, (None,))[0] or r.ground_truth)
            for r in eval_graded
        )
        parts += [
            "",
            "## Label corrections",
            "",
            "Four fixtures were corrected after Phase 1 so that every label follows one stated "
            "triage rule (ADR-0017); the Reviewer prompt states the same rule. The score "
            "against the labels as first written, from these same runs, is "
            f"**{original_correct}/{len(eval_graded)}**. Two corrections changed a label; two "
            "changed the claim instead (a missing document, a second red flag the scenario "
            "never meant to include) and kept the label.",
            "",
            _table(
                ["Claim", "Original label", "Label now", "What changed"],
                [
                    [cid, orig or current, current, why]
                    for cid, (orig, current, why) in sorted(results.revisions.items())
                ],
            ),
        ]
    parts += ["", "## Misses", ""]
    parts.append(
        _table(["Claim", "Category", "Expected", "Recommended", "Run"], miss_rows)
        if miss_rows
        else "None."
    )
    return "\n".join(parts) + "\n"


def cost_markdown(results: Results) -> str:
    graded = results.graded
    cost = results.cost
    by_category: dict[str, list[RunRow]] = defaultdict(list)
    for r in graded:
        by_category[r.category].append(r)
    category_rows = [
        [
            cat,
            str(len(rows)),
            f"${sum(r.cost_usd for r in rows):.4f}",
            f"${mean(r.cost_usd for r in rows):.4f}",
            f"${max(r.cost_usd for r in rows):.4f}",
            f"{mean(r.llm_calls for r in rows):.1f}",
            f"{mean(r.input_tokens + r.output_tokens for r in rows):,.0f}",
        ]
        for cat, rows in sorted(by_category.items(), key=lambda kv: _category_rank(kv[0]))
    ]
    provider_rows = [
        [
            p.provider,
            str(p.calls),
            str(p.failed_calls),
            f"{p.input_tokens:,}",
            f"{p.output_tokens:,}",
            f"${p.cost_usd:.4f}",
        ]
        for p in cost.by_provider
    ]
    guard_rows = [
        [
            r.claim_id,
            r.terminal_reason or "",
            str(r.step_count),
            str(r.llm_calls),
            str(r.send_backs),
            f"${r.cost_usd:.4f}",
            f"`{r.run_id}`",
        ]
        for r in results.runs
        if r.terminal_reason in GUARD_REASONS
    ]
    peak = max((r.cost_usd for r in graded), default=0.0)
    statuses = Counter(r.status for r in graded)
    parts = [
        "# Cost",
        "",
        "Spend as recorded per LLM call (provider-reported tokens times the configured "
        "per-model rate). Replays are excluded: they are served recorded answers and cost nothing. "
        "Generated by `claimguard report --out results/`.",
        "",
        "![Cost per claim](cost_chart.png)",
        "",
        f"- **{len(graded)} claims, ${sum(r.cost_usd for r in graded):.4f} in total**, "
        f"${mean(r.cost_usd for r in graded) if graded else 0:.4f} per claim on average, "
        f"${peak:.4f} at most.",
        f"- Budget ceiling: **${results.budget_usd:.2f} per claim**, enforced in code before "
        "every call (ceiling + at most one call)."
        + (f" The most expensive claim used {peak / results.budget_usd:.1%} of it."
           if peak else ""),
        f"- All runs recorded, including superseded ones: {cost.runs}, {cost.llm_calls} LLM "
        f"calls, ${cost.total_cost_usd:.4f}"
        + (
            f"; {cost.unpriced_calls} calls had no configured rate and count as $0."
            if cost.unpriced_calls
            else "."
        ),
        "- Who answered: the provider that returned each call. A provider that failed "
        "earlier in the fallback chain (a rate limit, an expired key) is not a row here; "
        "it is an errored `llm.provider` span in the run's trace.",
        "- Latest run per claim by status: "
        + ", ".join(f"{s} {n}" for s, n in sorted(statuses.items()))
        + ".",
        "",
        "## By category (latest run per claim)",
        "",
        _table(
            ["Category", "Claims", "Total", "Mean", "Max", "Calls / claim", "Tokens / claim"],
            category_rows,
        ),
        "",
        "## By provider (all runs)",
        "",
        _table(["Provider", "Calls", "Failed", "Input tokens", "Output tokens", "Cost"],
               provider_rows),
        "",
        "## Runs a guard stopped",
        "",
        "Every run, including superseded ones, that ended because a ceiling in code fired "
        "rather than because the Reviewer reached a recommendation.",
        "",
        _table(["Claim", "Guard", "Steps", "Calls", "Send-backs", "Cost", "Run"], guard_rows)
        if guard_rows
        else "None.",
    ]  # fmt: skip
    return "\n".join(parts) + "\n"


# --- chart -----------------------------------------------------------------------------


def write_cost_chart(results: Results, path: Path) -> Path:
    """Cost per claim (latest run), one bar per claim, grouped and colored by category.

    Runs a guard stopped are hatched, so that encoding never rests on color.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows = results.graded
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=160)
    fig.patch.set_facecolor("white")

    xs: list[float] = []
    group_spans: list[tuple[str, float, float]] = []
    x = 0.0
    previous: str | None = None
    for r in rows:
        if previous is not None and r.category != previous:
            x += 0.9  # a gap between categories
        if r.category != previous:
            group_spans.append((r.category, x, x))
        xs.append(x)
        cat, start, _ = group_spans[-1]
        group_spans[-1] = (cat, start, x)
        previous = r.category
        x += 1.0

    cents = [r.cost_usd * 100 for r in rows]
    for xi, r, c in zip(xs, rows, cents, strict=True):
        guarded = r.terminal_reason in GUARD_REASONS
        ax.bar(
            xi, c, width=0.78,
            color=CATEGORY_COLORS.get(r.category, "#999999"),
            edgecolor="white" if not guarded else TEXT_PRIMARY,
            linewidth=0 if not guarded else 0.6,
            hatch="////" if guarded else None,
            zorder=3,
        )  # fmt: skip

    ax.set_xticks(xs)
    ax.set_xticklabels([r.claim_id.split("-")[1] for r in rows], fontsize=7, color=TEXT_SECONDARY)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", length=0, colors=TEXT_SECONDARY)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel("Cost per claim (US cents)", color=TEXT_SECONDARY)
    top = max(cents, default=1.0)
    ax.set_ylim(0, top * 1.22)
    ax.set_xlim(-0.8, (xs[-1] if xs else 0) + 0.8)

    # Category names under each group: identity is never color alone.
    for cat, start, end in group_spans:
        ax.text(
            (start + end) / 2, -top * 0.11, cat, ha="center", va="top",
            fontsize=9, color=TEXT_PRIMARY, transform=ax.transData, clip_on=False,
        )  # fmt: skip

    total = sum(r.cost_usd for r in rows)
    fig.text(
        0.012, 0.965, "What each claim cost to triage", fontsize=13, weight="bold",
        color=TEXT_PRIMARY, ha="left", va="top",
    )  # fmt: skip
    # "\$": a bare "$" pair would be read as math text by matplotlib.
    fig.text(
        0.012, 0.905,
        f"{len(rows)} claims, \\${total:.3f} in total, latest run per claim. "
        f"The budget ceiling is \\${results.budget_usd:.2f} per claim, "
        f"{results.budget_usd * 100 / top:.0f} times the tallest bar, so it is off the scale.",
        fontsize=9, color=TEXT_SECONDARY, ha="left", va="top",
    )  # fmt: skip

    handles = [
        Patch(facecolor=CATEGORY_COLORS[c], label=c)
        for c in CATEGORY_ORDER
        if any(r.category == c for r in rows)
    ]
    if any(r.terminal_reason in GUARD_REASONS for r in rows):
        handles.append(
            Patch(
                facecolor="white",
                edgecolor=TEXT_PRIMARY,
                hatch="////",
                label="stopped by a guard",
            )
        )
    ax.legend(
        handles=handles, loc="upper left", ncol=len(handles), frameon=False,
        fontsize=8, handlelength=1.2, columnspacing=1.2, bbox_to_anchor=(0, 1.02),
    )  # fmt: skip

    fig.subplots_adjust(left=0.06, right=0.99, top=0.83, bottom=0.17)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path
