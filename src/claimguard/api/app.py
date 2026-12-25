"""FastAPI application factory for the orchestrator service."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from claimguard import __version__
from claimguard.api.routes import claims as claim_routes
from claimguard.api.routes import runs as run_routes
from claimguard.api.service import ClaimAlreadyDecidedError, Orchestrator
from claimguard.config import Settings, get_settings
from claimguard.graph.replay import ReplayError
from claimguard.graph.runner import (
    ClaimRunner,
    PayoutExceedsCapError,
    PayoutRequiredError,
    RunNotAwaitingApprovalError,
    RunNotFoundError,
)
from claimguard.llm.client import LLMClient
from claimguard.llm.fallback import build_default_chain
from claimguard.llm.provider_settings import ProviderSettings
from claimguard.tools.claims_system import ClaimsSystemClient
from claimguard.tracing.otel import configure_tracing, flush_tracing, instrument_app

log = logging.getLogger(__name__)

# Domain errors the routes let propagate, and the HTTP status each becomes.
_ERROR_STATUS: dict[type[Exception], int] = {
    RunNotFoundError: status.HTTP_404_NOT_FOUND,
    RunNotAwaitingApprovalError: status.HTTP_409_CONFLICT,
    ClaimAlreadyDecidedError: status.HTTP_409_CONFLICT,
    PayoutRequiredError: status.HTTP_422_UNPROCESSABLE_CONTENT,
    PayoutExceedsCapError: status.HTTP_422_UNPROCESSABLE_CONTENT,
    ReplayError: status.HTTP_422_UNPROCESSABLE_CONTENT,
}


async def _domain_error(_request: Request, exc: Exception) -> JSONResponse:
    code = next(c for t, c in _ERROR_STATUS.items() if isinstance(exc, t))
    return JSONResponse(status_code=code, content={"detail": str(exc)})


def create_app(
    settings: Settings | None = None,
    *,
    llm: LLMClient | None = None,
    claims: ClaimsSystemClient | None = None,
) -> FastAPI:
    """Build the orchestrator app.

    ``llm`` and ``claims`` default to the provider chain configured in the
    environment and an HTTP client for ``CLAIMGUARD_CLAIMS_SYSTEM_URL``; tests
    pass a scripted LLM and an in-process claims system instead.
    """
    settings = settings or get_settings()
    configure_tracing(settings.otel_service_name, settings.otel_exporter_otlp_endpoint)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            run_llm = llm
            if run_llm is None:
                chain = build_default_chain(ProviderSettings())
                stack.push_async_callback(chain.aclose)
                run_llm = chain
            run_claims = claims
            if run_claims is None:
                run_claims = ClaimsSystemClient(settings.claims_system_url)
                stack.push_async_callback(run_claims.aclose)
            runner = await stack.enter_async_context(
                ClaimRunner(settings, llm=run_llm, claims=run_claims)
            )
            orchestrator = Orchestrator(
                runner, run_claims, max_concurrent_runs=settings.max_concurrent_runs
            )
            stack.callback(flush_tracing)
            interrupted = orchestrator.recover_interrupted_runs()
            if interrupted:
                log.warning("ended %d run(s) interrupted by the last shutdown", len(interrupted))
            app.state.orchestrator = orchestrator
            try:
                yield
            finally:
                await orchestrator.shutdown()

    app = FastAPI(
        title="ClaimGuard Orchestrator",
        version=__version__,
        lifespan=lifespan,
        description=(
            "Supervised multi-agent claims triage. Bounded by code-enforced ceilings, "
            "fully traced, replayable, and gated by a human before any payout action."
        ),
    )
    app.state.settings = settings
    instrument_app(app)
    app.include_router(claim_routes.router)
    app.include_router(run_routes.router)

    for error in _ERROR_STATUS:
        app.add_exception_handler(error, _domain_error)

    @app.get("/healthz", tags=["ops"])
    def healthz() -> dict[str, str]:
        return {"status": "ok", "service": "claimguard-api", "version": __version__}

    return app
