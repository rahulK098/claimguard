"""Run the 10 clean fixtures through the real LLM provider chain (Phase 4's live check).

The mock claims system runs in-process, so no Docker is needed; only the LLM
calls leave the machine. Each run parks at the human gate; with --decide the
script then plays a human who follows the Reviewer: it approves an `approve`
recommendation at the recommended payout, rejects a `deny`, and leaves a
`needs_info` parked (approving that would need a human to name an amount).
The decision is written through the HMAC-gated endpoint.

    uv run python scripts/run_clean_fixtures.py           # park only
    uv run python scripts/run_clean_fixtures.py --decide  # and decide

Needs provider credentials in .env (see env.example). Spends real money:
roughly three LLM calls per claim, each run capped by CLAIMGUARD_BUDGET_USD.
"""

from __future__ import annotations

import argparse
import asyncio
import tempfile
from pathlib import Path

import httpx

from claimguard.config import Settings
from claimguard.fixtures import load_fixtures_by_category
from claimguard.graph.runner import ClaimRunner
from claimguard.llm.fallback import build_default_chain
from claimguard.llm.provider_settings import ProviderSettings
from claimguard.schemas.approval import ApprovalDecision, ApprovalRequest
from claimguard.schemas.claim import ClaimCategory, ClaimInput
from claimguard.tools.claims_system import ClaimsSystemClient
from claims_system.app import create_app
from claims_system.config import Settings as ClaimsSystemSettings

REPO = Path(__file__).resolve().parents[1]


async def main(decide: bool, db_path: Path) -> int:
    settings = Settings(db_path=db_path, fixtures_dir=REPO / "data" / "claims")
    llm = build_default_chain(ProviderSettings())
    print(f"providers, in fallback order: {', '.join(llm.provider_names)}")

    with tempfile.TemporaryDirectory() as tmp:
        claims_app = create_app(
            ClaimsSystemSettings(
                approval_secret=settings.approval_secret,
                db_path=Path(tmp) / "claims_system.db",
                fixtures_dir=settings.fixtures_dir,
                benchmarks_path=REPO / "data" / "benchmarks" / "repair_costs.json",
            )
        )
        async with claims_app.router.lifespan_context(claims_app):
            claims = ClaimsSystemClient(
                "http://claims-system.local", transport=httpx.ASGITransport(app=claims_app)
            )
            fixtures = load_fixtures_by_category(settings.fixtures_dir)[ClaimCategory.CLEAN]
            matched = 0
            total_cost = 0.0
            async with ClaimRunner(settings, llm=llm, claims=claims) as runner:
                for fixture in fixtures:
                    run = await runner.start(
                        ClaimInput.from_fixture(fixture),
                        ground_truth=fixture.ground_truth.expected_outcome,
                    )
                    human = {"approve": ApprovalDecision.APPROVE, "deny": ApprovalDecision.REJECT}
                    if (
                        decide
                        and run.status.value == "awaiting_approval"
                        and run.recommendation in human
                    ):
                        run = await runner.decide(
                            run.run_id,
                            ApprovalRequest(
                                decision=human[run.recommendation], actor="live-run-script"
                            ),
                        )
                    ok = run.recommendation == fixture.ground_truth.expected_outcome.value
                    matched += ok
                    total_cost += run.cost_usd
                    print(
                        f"{fixture.claim_id}  {run.status.value:<20} "
                        f"recommendation={run.recommendation!s:<20} "
                        f"{'match' if ok else 'MISMATCH':<8} calls={run.llm_calls} "
                        f"cost=${run.cost_usd:.4f}  path={' > '.join(run.node_path)}"
                    )
            await claims.aclose()
    await llm.aclose()
    print(f"\n{matched}/{len(fixtures)} match ground truth; total cost ${total_cost:.4f}")
    print(f"runs, steps and LLM calls recorded in {db_path}")
    return 0 if matched == len(fixtures) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--decide", action="store_true", help="decide each parked run as the Reviewer recommends"
    )
    parser.add_argument(
        "--db", type=Path, default=REPO / "data" / "runtime" / "phase4-live.db", help="run log"
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.decide, args.db)))
