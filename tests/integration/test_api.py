"""The orchestrator API end to end: real app, real graph, real SQLite and the
real mock claims system in-process, with only the LLM scripted."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from claimguard.api.app import create_app
from claimguard.config import Settings
from claimguard.fixtures import load_fixture_by_id
from claimguard.llm.fake import FakeClient
from claimguard.schemas.claim import ClaimInput
from claimguard.schemas.handoffs import ReviewDecision
from claimguard.store.db import connect
from claimguard.store.runs import RunStore
from claimguard.tools.claims_system import ClaimsSystemClient
from tests.integration.llm_scripts import CLAIM_ID, _review, _script

ApiFactory = Callable[..., Any]


@pytest.fixture
def make_api(settings: Settings, claims_system_client: ClaimsSystemClient) -> ApiFactory:
    @asynccontextmanager
    async def make(
        llm: FakeClient | None = None,
        claims: ClaimsSystemClient | None = None,
        **overrides: object,
    ) -> AsyncIterator[httpx.AsyncClient]:
        app = create_app(
            settings.model_copy(update=overrides),
            llm=llm or FakeClient(_script(), cost_usd_per_call=0.01),
            claims=claims or claims_system_client,
        )
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://api") as client:
                yield client

    return make


@pytest.fixture
async def api(make_api: ApiFactory) -> AsyncIterator[httpx.AsyncClient]:
    async with make_api() as client:
        yield client


async def _parked(api: httpx.AsyncClient, fixture_id: str = CLAIM_ID) -> dict[str, Any]:
    resp = await api.post("/claims?wait=true", json={"fixture_id": fixture_id})
    assert resp.status_code == 200, resp.text
    body: dict[str, Any] = resp.json()
    assert body["status"] == "awaiting_approval"
    return body


async def _poll_until_settled(api: httpx.AsyncClient, run_id: str) -> dict[str, Any]:
    for _ in range(200):
        detail: dict[str, Any] = (await api.get(f"/runs/{run_id}")).json()
        if detail["status"] != "running":
            return detail
        await asyncio.sleep(0.01)
    raise AssertionError(f"run {run_id} still running")


# --- submitting claims ------------------------------------------------------------


async def test_submit_a_fixture_and_wait_for_it_to_park(api: httpx.AsyncClient) -> None:
    run = await _parked(api)
    assert run["claim_id"] == CLAIM_ID
    assert run["recommendation"] == "approve"
    assert run["ground_truth"] == "approve"
    assert run["node_path"] == ["extractor", "investigator", "reviewer"]
    assert run["cost_usd"] == pytest.approx(0.03)


async def test_submit_returns_at_once_and_the_run_finishes_in_the_background(
    api: httpx.AsyncClient,
) -> None:
    resp = await api.post("/claims", json={"fixture_id": CLAIM_ID})
    assert resp.status_code == 202
    accepted = resp.json()
    assert accepted["status"] == "running"

    detail = await _poll_until_settled(api, accepted["run_id"])
    assert detail["status"] == "awaiting_approval"
    assert [s["node"] for s in detail["steps"]] == ["extractor", "investigator", "reviewer"]
    assert detail["steps"][-1]["decision"]["decision"] == "approve"


async def test_submit_an_inline_claim(api: httpx.AsyncClient, settings: Settings) -> None:
    claim = ClaimInput.from_fixture(load_fixture_by_id(settings.fixtures_dir, CLAIM_ID))
    resp = await api.post("/claims?wait=true", json={"claim": claim.model_dump(mode="json")})
    assert resp.status_code == 200
    assert resp.json()["status"] == "awaiting_approval"
    assert resp.json()["ground_truth"] is None  # only fixtures carry one


@pytest.mark.parametrize(
    "body",
    [{}, {"fixture_id": CLAIM_ID, "claim": {"claim_id": "x"}}],
    ids=["neither", "both"],
)
async def test_a_submission_names_exactly_one_claim(
    api: httpx.AsyncClient, body: dict[str, Any]
) -> None:
    assert (await api.post("/claims", json=body)).status_code == 422


async def test_an_oversized_document_is_refused_before_any_model_sees_it(
    api: httpx.AsyncClient, settings: Settings
) -> None:
    claim = ClaimInput.from_fixture(load_fixture_by_id(settings.fixtures_dir, CLAIM_ID))
    body = claim.model_dump(mode="json")
    body["documents"][0]["text"] = "x" * 20_001
    resp = await api.post("/claims", json={"claim": body})
    assert resp.status_code == 422
    assert (await api.get("/runs")).json() == []


async def test_an_unknown_fixture_is_404(api: httpx.AsyncClient) -> None:
    assert (await api.post("/claims", json={"fixture_id": "CLM-999"})).status_code == 404


# --- the human gate over HTTP -------------------------------------------------------


async def test_approve_writes_the_decision_of_record(api: httpx.AsyncClient) -> None:
    await _parked(api)
    resp = await api.post(f"/claims/{CLAIM_ID}/approve", json={"actor": "adjuster-7"})
    assert resp.status_code == 200
    assert (resp.json()["status"], resp.json()["terminal_reason"]) == ("completed", "completed")

    claim = (await api.get(f"/claims/{CLAIM_ID}")).json()
    record = claim["decision_of_record"]
    assert (record["decision"], record["payout_usd"], record["actor"]) == (
        "approve",
        1600.0,
        "adjuster-7",
    )
    assert claim["latest_run"]["node_path"][-2:] == ["human_gate", "writeback"]


async def test_reject_writes_a_denial(api: httpx.AsyncClient) -> None:
    await _parked(api)
    resp = await api.post(f"/claims/{CLAIM_ID}/reject", json={"actor": "adjuster-7"})
    assert resp.json()["status"] == "rejected"
    record = (await api.get(f"/claims/{CLAIM_ID}")).json()["decision_of_record"]
    assert (record["decision"], record["payout_usd"]) == ("reject", None)


async def test_nothing_is_written_before_a_human_decides(api: httpx.AsyncClient) -> None:
    await _parked(api)
    assert (await api.get(f"/claims/{CLAIM_ID}")).json()["decision_of_record"] is None


async def test_deciding_a_claim_with_nothing_parked_is_409(api: httpx.AsyncClient) -> None:
    resp = await api.post(f"/claims/{CLAIM_ID}/approve", json={"actor": "a"})
    assert resp.status_code == 409


async def test_a_claim_gets_one_decision_of_record(
    api: httpx.AsyncClient, settings: Settings
) -> None:
    first = await _parked(api)
    second = await _parked(api)
    await api.post(f"/claims/{CLAIM_ID}/approve", json={"actor": "a", "run_id": first["run_id"]})

    resp = await api.post(
        f"/claims/{CLAIM_ID}/approve", json={"actor": "b", "run_id": second["run_id"]}
    )
    assert resp.status_code == 409
    assert "already has a decision" in resp.json()["detail"]
    conn = connect(settings.db_path)
    try:
        assert RunStore(conn).count_approvals(second["run_id"]) == 0  # no token minted
    finally:
        conn.close()


async def test_a_run_id_must_belong_to_the_claim(api: httpx.AsyncClient) -> None:
    run = await _parked(api)
    resp = await api.post("/claims/CLM-002/approve", json={"actor": "a", "run_id": run["run_id"]})
    assert resp.status_code == 404


async def test_approving_without_a_recommended_payout_needs_an_amount(
    make_api: ApiFactory,
) -> None:
    llm = FakeClient(_script(reviewer=_review(ReviewDecision.NEEDS_INFO)))
    async with make_api(llm=llm) as api:
        await _parked(api)
        refused = await api.post(f"/claims/{CLAIM_ID}/approve", json={"actor": "a"})
        assert refused.status_code == 422
        done = await api.post(f"/claims/{CLAIM_ID}/approve", json={"actor": "a", "payout_usd": 900})
        assert done.status_code == 200
        record = (await api.get(f"/claims/{CLAIM_ID}")).json()["decision_of_record"]
        assert record["payout_usd"] == 900.0


async def test_a_payout_above_what_the_policy_can_pay_is_422(api: httpx.AsyncClient) -> None:
    await _parked(api)
    resp = await api.post(f"/claims/{CLAIM_ID}/approve", json={"actor": "a", "payout_usd": 1e6})
    assert resp.status_code == 422
    assert "more than this claim can pay" in resp.json()["detail"]
    assert (await api.get(f"/claims/{CLAIM_ID}")).json()["decision_of_record"] is None


# --- batch, listing, reports ---------------------------------------------------------


async def test_batch_by_category_then_report(api: httpx.AsyncClient) -> None:
    resp = await api.post("/claims/batch?wait=true", json={"category": "clean"})
    assert resp.status_code == 200
    runs = resp.json()
    assert len(runs) == 10
    assert {r["status"] for r in runs} == {"awaiting_approval"}

    accuracy = (await api.get("/reports/accuracy")).json()
    assert (accuracy["graded"], accuracy["correct"], accuracy["accuracy"]) == (10, 10, 1.0)
    assert accuracy["confusion"] == {"approve": {"approve": 10}}

    cost = (await api.get("/reports/cost")).json()
    assert cost["runs"] == 10
    assert cost["llm_calls"] == 30
    assert cost["total_cost_usd"] == pytest.approx(0.30)
    assert cost["runs_by_status"] == {"awaiting_approval": 10}


async def test_batch_by_ids_rejects_an_unknown_id_before_starting_anything(
    api: httpx.AsyncClient,
) -> None:
    resp = await api.post("/claims/batch", json={"claim_ids": ["CLM-001", "CLM-999"]})
    assert resp.status_code == 404
    assert (await api.get("/runs")).json() == []


async def test_list_runs_filters(api: httpx.AsyncClient) -> None:
    await _parked(api, "CLM-001")
    run2 = await _parked(api, "CLM-002")
    await api.post("/claims/CLM-002/reject", json={"actor": "a"})

    parked = (await api.get("/runs", params={"status": "awaiting_approval"})).json()
    assert [r["claim_id"] for r in parked] == ["CLM-001"]
    for_claim = (await api.get("/runs", params={"claim_id": "CLM-002"})).json()
    assert [r["run_id"] for r in for_claim] == [run2["run_id"]]
    assert len((await api.get("/runs")).json()) == 2


async def test_unknown_run_and_claim_are_404(api: httpx.AsyncClient) -> None:
    assert (await api.get("/runs/run-nope")).status_code == 404
    assert (await api.get("/claims/CLM-001")).status_code == 404


# --- every run ends in a defined state ----------------------------------------------


async def test_an_unreachable_claims_system_ends_the_run_in_manual_review(
    make_api: ApiFactory,
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    down = ClaimsSystemClient("http://down", transport=httpx.MockTransport(refuse))
    async with make_api(claims=down) as api:
        run = (await api.post("/claims?wait=true", json={"fixture_id": CLAIM_ID})).json()
    await down.aclose()

    assert (run["status"], run["terminal_reason"]) == ("needs_manual_review", "error")
    assert "ConnectError" in run["error"]
    assert run["ended_at"] is not None


async def test_a_run_left_executing_by_a_previous_process_is_ended_on_startup(
    make_api: ApiFactory, settings: Settings
) -> None:
    conn = connect(settings.db_path)
    RunStore(conn).create_run(run_id="run-orphan", claim_id=CLAIM_ID)
    conn.close()

    async with make_api() as api:
        run = (await api.get("/runs/run-orphan")).json()

    assert (run["status"], run["terminal_reason"]) == ("needs_manual_review", "error")
    assert "interrupted" in run["error"]
