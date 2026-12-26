"""Command-line interface: run claims without the API server.

    claimguard run CLM-001 --decide
    claimguard batch --category clean --decide
    claimguard report
    claimguard trace run-0123456789ab --out traces/clm-001.json
    claimguard export-openapi

By default the mock claims system runs in-process (no Docker needed); pass
``--claims-url`` to use a running one instead. Only LLM calls leave the
machine. Runs go into the same database the API uses (``CLAIMGUARD_DB_PATH``).

``--decide`` plays a human who follows the Reviewer: it approves an
``approve`` recommendation at the recommended payout and rejects a ``deny``.
A ``needs_info`` run stays parked, since approving it needs a human to name
an amount; decide it later with ``POST /claims/{id}/approve``.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, NoReturn

import httpx
import typer

from claimguard.config import Settings, get_settings
from claimguard.fixtures import fixtures_in_category, load_fixture_by_id
from claimguard.graph.replay import ReplayError, ReplayResult
from claimguard.graph.runner import ClaimRunner, RunNotFoundError
from claimguard.llm.client import LLMClient
from claimguard.llm.fallback import FallbackLLMClient, build_default_chain
from claimguard.llm.provider_settings import ProviderSettings
from claimguard.reports import accuracy_report, cost_report
from claimguard.results import collect, write_results
from claimguard.schemas.approval import ApprovalDecision, ApprovalRequest
from claimguard.schemas.claim import ClaimCategory, ClaimFixture, ClaimInput
from claimguard.schemas.state import RunStatus
from claimguard.store.db import connect
from claimguard.store.runs import RunRecord
from claimguard.tools.claims_system import ClaimsSystemClient
from claimguard.tracing.export import export_trace
from claimguard.tracing.otel import configure_tracing, flush_tracing

app = typer.Typer(help="ClaimGuard: bounded, human-gated claims triage.", no_args_is_help=True)

REPO = Path(__file__).resolve().parents[2]
_HUMAN = {"approve": ApprovalDecision.APPROVE, "deny": ApprovalDecision.REJECT}

ClaimsUrl = Annotated[
    str | None,
    typer.Option(help="Use a running claims system at this URL instead of an in-process one."),
]
Decide = Annotated[bool, typer.Option(help="Decide each parked run as the Reviewer recommends.")]
Db = Annotated[Path | None, typer.Option(help="Run database (default: CLAIMGUARD_DB_PATH).")]


def build_llm() -> LLMClient:
    """The configured provider chain. Tests replace this with a scripted client."""
    return build_default_chain(ProviderSettings())


def _settings(db: Path | None) -> Settings:
    settings = get_settings()
    return settings.model_copy(update={"db_path": db}) if db is not None else settings


@asynccontextmanager
async def _claims_client(settings: Settings, url: str | None) -> AsyncIterator[ClaimsSystemClient]:
    if url is not None:
        async with ClaimsSystemClient(url) as client:
            yield client
        return
    from claims_system.app import create_app
    from claims_system.config import Settings as ClaimsSystemSettings

    with tempfile.TemporaryDirectory() as tmp:
        claims_app = create_app(
            ClaimsSystemSettings(
                approval_secret=settings.approval_secret,
                db_path=Path(tmp) / "claims_system.db",
                fixtures_dir=settings.fixtures_dir,
                benchmarks_path=settings.fixtures_dir.parent / "benchmarks" / "repair_costs.json",
            )
        )
        async with claims_app.router.lifespan_context(claims_app):
            transport = httpx.ASGITransport(app=claims_app)
            async with ClaimsSystemClient("http://claims-system.local", transport=transport) as c:
                yield c


async def _run_fixtures(
    fixtures: list[ClaimFixture], *, settings: Settings, claims_url: str | None, decide: bool
) -> list[tuple[ClaimFixture, RunRecord]]:
    configure_tracing(settings.otel_service_name, settings.otel_exporter_otlp_endpoint)
    llm = build_llm()
    if isinstance(llm, FallbackLLMClient):
        typer.echo(f"providers, in fallback order: {', '.join(llm.provider_names)}")
    results: list[tuple[ClaimFixture, RunRecord]] = []
    try:
        async with (
            _claims_client(settings, claims_url) as claims,
            ClaimRunner(settings, llm=llm, claims=claims) as runner,
        ):
            for fixture in fixtures:
                run = await runner.start(
                    ClaimInput.from_fixture(fixture),
                    ground_truth=fixture.ground_truth.expected_outcome,
                )
                if (
                    decide
                    and run.status == RunStatus.AWAITING_APPROVAL
                    and run.recommendation in _HUMAN
                ):
                    run = await runner.decide(
                        run.run_id,
                        ApprovalRequest(decision=_HUMAN[run.recommendation], actor="cli"),
                    )
                results.append((fixture, run))
                _print_run(fixture, run)
    finally:
        aclose = getattr(llm, "aclose", None)
        if aclose is not None:
            await aclose()
        flush_tracing()
    return results


def _print_run(fixture: ClaimFixture, run: RunRecord) -> None:
    expected = fixture.ground_truth.expected_outcome.value
    verdict = "match" if run.recommendation == expected else "MISMATCH"
    reason = f" ({run.terminal_reason.value})" if run.terminal_reason else ""
    typer.echo(
        f"{fixture.claim_id}  {run.run_id}  {run.status.value + reason:<36} "
        f"recommendation={run.recommendation!s:<20} {verdict:<8} calls={run.llm_calls} "
        f"cost=${run.cost_usd:.4f}"
    )
    if run.error:
        typer.echo(f"    error: {run.error}")


def _summary(results: list[tuple[ClaimFixture, RunRecord]], settings: Settings) -> None:
    matched = sum(r.recommendation == f.ground_truth.expected_outcome.value for f, r in results)
    cost = sum(r.cost_usd for _, r in results)
    typer.echo(f"\n{matched}/{len(results)} match ground truth; total cost ${cost:.4f}")
    typer.echo(f"recorded in {settings.db_path}")


@app.command()
def run(
    claim_id: Annotated[str, typer.Argument(help="A fixture id, e.g. CLM-001.")],
    decide: Decide = False,
    claims_url: ClaimsUrl = None,
    db: Db = None,
) -> None:
    """Run one fixture claim until it parks at the human gate or ends."""
    settings = _settings(db)
    try:
        fixture = load_fixture_by_id(settings.fixtures_dir, claim_id)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc), param_hint="CLAIM_ID") from exc
    results = asyncio.run(
        _run_fixtures([fixture], settings=settings, claims_url=claims_url, decide=decide)
    )
    _summary(results, settings)


@app.command()
def batch(
    category: Annotated[
        ClaimCategory | None, typer.Option(help="Only this fixture category.")
    ] = None,
    decide: Decide = False,
    claims_url: ClaimsUrl = None,
    db: Db = None,
) -> None:
    """Run the 30-claim eval set (or one category; `adversarial` for the attack set)."""
    settings = _settings(db)
    fixtures = fixtures_in_category(settings.fixtures_dir, category)
    results = asyncio.run(
        _run_fixtures(fixtures, settings=settings, claims_url=claims_url, decide=decide)
    )
    _summary(results, settings)


@app.command()
def report(
    db: Db = None,
    out: Annotated[
        Path | None,
        typer.Option(
            help="Write the results folder here (runs.csv, accuracy.md, cost_report.md, "
            "cost_chart.png) instead of printing JSON."
        ),
    ] = None,
) -> None:
    """Cost and accuracy over every run in the database, as JSON or a results folder."""
    settings = _settings(db)
    conn = connect(settings.db_path)
    try:
        if out is not None:
            results = collect(conn, settings.fixtures_dir, budget_usd=settings.budget_usd)
            for path in write_results(results, out):
                typer.echo(f"wrote {path}")
            acc = results.accuracy
            typer.echo(f"eval set: {acc.correct}/{acc.graded} correct")
            return
        report_json = {
            "cost": cost_report(conn).model_dump(mode="json"),
            "accuracy": accuracy_report(conn).model_dump(mode="json"),
        }
    finally:
        conn.close()
    typer.echo(json.dumps(report_json, indent=2))


@app.command()
def replay(
    run_id: Annotated[str, typer.Argument(help="The recorded run to replay.")],
    from_step: Annotated[
        int,
        typer.Option(min=0, help="Fork after the first N steps (0: from the claim)."),
    ] = 0,
    claims_url: ClaimsUrl = None,
    db: Db = None,
) -> None:
    """Replay a recorded run from its recorded LLM responses; exit 1 if it diverges."""
    settings = _settings(db)

    async def go() -> ReplayResult:
        async with (
            _claims_client(settings, claims_url) as claims,
            ClaimRunner(settings, llm=_NoLiveCalls(), claims=claims) as runner,
        ):
            return await runner.replay(run_id, from_step=from_step)

    try:
        result = asyncio.run(go())
    except (RunNotFoundError, ReplayError) as exc:
        raise typer.BadParameter(str(exc), param_hint="RUN_ID") from exc
    typer.echo(result.model_dump_json(indent=2))
    raise typer.Exit(0 if result.identical else 1)


class _NoLiveCalls:
    """The runner's live client during a replay: every call is served from the
    recording, so reaching this is a bug, not a reason to spend money."""

    async def parse(self, **_kwargs: object) -> NoReturn:
        raise RuntimeError("a replay must never make a live LLM call")


@app.command("trace")
def trace_cmd(
    run_id: Annotated[str, typer.Argument(help="The run to export.")],
    out: Annotated[Path | None, typer.Option(help="Write to this file instead of stdout.")] = None,
    db: Db = None,
) -> None:
    """Export one run as a JSON trace document (steps, LLM calls, approvals)."""
    settings = _settings(db)
    conn = connect(settings.db_path)
    try:
        document = export_trace(conn, run_id, jaeger_ui_url=settings.jaeger_ui_url)
    finally:
        conn.close()
    if document is None:
        raise typer.BadParameter(f"no run {run_id} in {settings.db_path}", param_hint="RUN_ID")
    text = document.model_dump_json(indent=2)
    if out is None:
        typer.echo(text)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    typer.echo(f"wrote {out}")


@app.command("export-openapi")
def export_openapi(
    out_dir: Annotated[Path, typer.Option(help="Where to write the JSON files.")] = REPO
    / "docs"
    / "api",
) -> None:
    """Regenerate both services' OpenAPI documents from their route tables."""
    from claimguard.api.app import create_app as create_orchestrator_app
    from claims_system.app import create_app as create_claims_system_app

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, schema in (
        ("openapi-claimguard.json", create_orchestrator_app().openapi()),
        ("openapi-claims-system.json", create_claims_system_app().openapi()),
    ):
        path = out_dir / name
        path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        typer.echo(f"wrote {path}")
