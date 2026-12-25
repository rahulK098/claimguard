"""Deterministic replay: a recorded run re-run from its recorded LLM responses
must reach the same place by the same path, with no live call."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, NoReturn

import httpx
import pytest
from typer.testing import CliRunner

from claimguard import cli
from claimguard.api.app import create_app
from claimguard.config import Settings
from claimguard.fixtures import load_fixture_by_id
from claimguard.graph.replay import ReplayError
from claimguard.graph.runner import ClaimRunner, RunNotAwaitingApprovalError
from claimguard.llm.client import LLMClient, ProviderCallError
from claimguard.llm.fake import FakeClient
from claimguard.reports import cost_report
from claimguard.schemas.approval import ApprovalDecision, ApprovalRequest
from claimguard.schemas.claim import ClaimInput
from claimguard.schemas.handoffs import ReviewDecision
from claimguard.schemas.state import RunStatus, TerminalReason
from claimguard.store.runs import RunRecord
from claimguard.tools.claims_system import ClaimsSystemClient
from tests.integration.llm_scripts import CLAIM_ID, _extraction, _review, _script

SEND_BACK = _review(ReviewDecision.SEND_BACK)
APPROVE = _review(ReviewDecision.APPROVE)


class NoLiveCalls:
    """A replay must be served entirely from the recording."""

    async def parse(self, **_kwargs: object) -> NoReturn:
        raise AssertionError("a replay made a live LLM call")


RunnerFactory = Callable[..., Any]


@pytest.fixture
def make_runner(settings: Settings, claims_system_client: ClaimsSystemClient) -> RunnerFactory:
    @asynccontextmanager
    async def make(llm: LLMClient, **limits: object) -> AsyncIterator[ClaimRunner]:
        async with ClaimRunner(
            settings.model_copy(update=limits), llm=llm, claims=claims_system_client
        ) as runner:
            yield runner

    return make


def _claim(settings: Settings) -> ClaimInput:
    return ClaimInput.from_fixture(load_fixture_by_id(settings.fixtures_dir, CLAIM_ID))


async def _record(
    make_runner: RunnerFactory, settings: Settings, llm: LLMClient, **limits: object
) -> RunRecord:
    async with make_runner(llm, **limits) as runner:
        record: RunRecord = await runner.start(_claim(settings))
    return record


@pytest.mark.parametrize(
    ("script", "limits", "status", "reason"),
    [
        pytest.param(_script(), {}, RunStatus.AWAITING_APPROVAL, None, id="parked"),
        pytest.param(
            _script(reviewer=[SEND_BACK, APPROVE]), {}, RunStatus.AWAITING_APPROVAL, None,
            id="send-back-then-parked",
        ),
        pytest.param(
            _script(reviewer=SEND_BACK), {}, RunStatus.NEEDS_MANUAL_REVIEW,
            TerminalReason.LOOP_GUARD, id="loop-guard",
        ),
        pytest.param(
            _script(extractor=[ProviderCallError("fake", "timeout"), _extraction()]), {},
            RunStatus.AWAITING_APPROVAL, None, id="retried-call",
        ),
        pytest.param(
            _script(extractor=ProviderCallError("fake", "timeout")), {},
            RunStatus.NEEDS_MANUAL_REVIEW, TerminalReason.LLM_FAILURE, id="llm-failure",
        ),
        pytest.param(
            _script(reviewer=SEND_BACK), {"max_send_backs": 50, "max_llm_calls": 50},
            RunStatus.NEEDS_MANUAL_REVIEW, TerminalReason.STEP_CEILING, id="step-ceiling",
        ),
    ],
)  # fmt: skip
async def test_a_replay_from_the_start_is_identical(
    make_runner: RunnerFactory,
    settings: Settings,
    script: dict[str, Any],
    limits: dict[str, object],
    status: RunStatus,
    reason: TerminalReason | None,
) -> None:
    source = await _record(make_runner, settings, FakeClient(script), **limits)
    assert (source.status, source.terminal_reason) == (status, reason)

    # A fresh runner, as after a restart, whose live client must never be called.
    async with make_runner(NoLiveCalls(), **limits) as runner:
        result = await runner.replay(source.run_id)
        replay = runner.runs.get_run(result.replay_run_id)

    assert result.identical, result.differences
    assert result.replay.node_path == source.node_path
    assert replay is not None and replay.source_run_id == source.run_id


async def test_a_budget_stop_replays_identically_from_recorded_costs(
    make_runner: RunnerFactory, settings: Settings
) -> None:
    source = await _record(make_runner, settings, FakeClient(_script(), cost_usd_per_call=0.2))
    assert source.terminal_reason is TerminalReason.BUDGET_EXCEEDED

    async with make_runner(NoLiveCalls()) as runner:
        result = await runner.replay(source.run_id)

    assert result.identical, result.differences
    assert result.replay.cost_usd == pytest.approx(source.cost_usd)


async def test_a_decided_run_replays_up_to_the_gate_and_writes_nothing(
    make_runner: RunnerFactory, settings: Settings, claims_system_client: ClaimsSystemClient
) -> None:
    async with make_runner(FakeClient(_script())) as runner:
        source = await runner.start(_claim(settings))
        done = await runner.decide(
            source.run_id, ApprovalRequest(decision=ApprovalDecision.APPROVE)
        )
        written = (await claims_system_client.get_decision_status(CLAIM_ID))["decision"]
    assert done.node_path[-2:] == ["human_gate", "writeback"]

    async with make_runner(NoLiveCalls()) as runner:
        result = await runner.replay(source.run_id)
        assert runner.runs.count_approvals(result.replay_run_id) == 0

    assert result.identical, result.differences
    assert result.expected.status is RunStatus.AWAITING_APPROVAL
    assert result.replay.node_path == ["extractor", "investigator", "reviewer"]
    assert (await claims_system_client.get_decision_status(CLAIM_ID))["decision"] == written


async def test_a_replay_forked_after_step_n_runs_only_the_rest(
    make_runner: RunnerFactory, settings: Settings
) -> None:
    source = await _record(
        make_runner, settings, FakeClient(_script(reviewer=[SEND_BACK, APPROVE]))
    )

    async with make_runner(NoLiveCalls()) as runner:
        result = await runner.replay(source.run_id, from_step=3)
        steps = runner.runs.get_steps(result.replay_run_id)

    assert result.identical, result.differences
    assert result.from_step == 3
    assert [s.node for s in steps] == ["investigator", "reviewer"]  # steps 3 and 4 only
    assert [s.step_index for s in steps] == [3, 4]


@pytest.mark.parametrize("from_step", [4, 99])
async def test_a_replay_cannot_start_past_the_gate(
    make_runner: RunnerFactory, settings: Settings, from_step: int
) -> None:
    async with make_runner(FakeClient(_script())) as runner:
        source = await runner.start(_claim(settings))
        await runner.decide(source.run_id, ApprovalRequest(decision=ApprovalDecision.APPROVE))
        with pytest.raises(ReplayError, match="past the human gate"):
            await runner.replay(source.run_id, from_step=from_step)


async def test_a_tampered_recording_is_caught(
    make_runner: RunnerFactory, settings: Settings
) -> None:
    source = await _record(make_runner, settings, FakeClient(_script()))
    conn = sqlite3.connect(settings.db_path)
    conn.execute(
        "UPDATE llm_calls SET response_json = ? WHERE run_id = ? AND node = 'reviewer'",
        (SEND_BACK.model_dump_json(), source.run_id),
    )
    conn.commit()
    conn.close()

    async with make_runner(NoLiveCalls()) as runner:
        result = await runner.replay(source.run_id)

    # The reviewer now sends back, so the replay asks for a fourth call the
    # source never made: it diverges, and says where.
    assert not result.identical
    assert any(d.startswith("node_path:") for d in result.differences)
    assert any("ReplayExhaustedError" in d for d in result.differences)


async def test_a_replay_is_never_decided(make_runner: RunnerFactory, settings: Settings) -> None:
    source = await _record(make_runner, settings, FakeClient(_script()))
    async with make_runner(NoLiveCalls()) as runner:
        result = await runner.replay(source.run_id)
        with pytest.raises(RunNotAwaitingApprovalError, match="replay"):
            await runner.decide(
                result.replay_run_id, ApprovalRequest(decision=ApprovalDecision.APPROVE)
            )


async def test_replays_stay_out_of_listings_and_reports(
    make_runner: RunnerFactory, settings: Settings
) -> None:
    source = await _record(make_runner, settings, FakeClient(_script(), cost_usd_per_call=0.01))
    async with make_runner(NoLiveCalls()) as runner:
        await runner.replay(source.run_id)
        assert [r.run_id for r in runner.runs.list_runs()] == [source.run_id]
        assert len(runner.runs.list_runs(include_replays=True)) == 2
        assert runner.runs.latest_run(CLAIM_ID) == runner.runs.get_run(source.run_id)
        report = cost_report(runner.conn)

    assert report.runs == 1
    assert report.total_cost_usd == pytest.approx(0.03)  # not doubled by the replay


# --- over HTTP and from the CLI --------------------------------------------------------


async def test_the_replay_endpoint(
    settings: Settings, claims_system_client: ClaimsSystemClient
) -> None:
    app = create_app(settings, llm=FakeClient(_script()), claims=claims_system_client)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://api") as api:
            run = (await api.post("/claims?wait=true", json={"fixture_id": CLAIM_ID})).json()
            result = (await api.post(f"/runs/{run['run_id']}/replay")).json()
            past_gate = await api.post(f"/runs/{run['run_id']}/replay?from_step=9")
            replay_view = (await api.get(f"/runs/{result['replay_run_id']}")).json()
            listed = (await api.get("/runs")).json()
            with_replays = (await api.get("/runs?include_replays=true")).json()

    assert result["identical"] is True
    assert result["differences"] == []
    assert past_gate.status_code == 422
    assert replay_view["source_run_id"] == run["run_id"]
    assert [r["run_id"] for r in listed] == [run["run_id"]]
    assert len(with_replays) == 2


def test_the_cli_replays_and_exits_nonzero_on_divergence(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "build_llm", lambda: FakeClient(_script()))
    assert CliRunner().invoke(cli.app, ["run", CLAIM_ID]).exit_code == 0
    conn = sqlite3.connect(settings.db_path)
    (source_id,) = conn.execute("SELECT run_id FROM runs").fetchone()

    ok = CliRunner().invoke(cli.app, ["replay", source_id])
    assert ok.exit_code == 0, ok.output
    assert json.loads(ok.output)["identical"] is True

    conn.execute("DELETE FROM llm_calls WHERE run_id = ? AND node = 'reviewer'", (source_id,))
    conn.commit()
    conn.close()
    diverged = CliRunner().invoke(cli.app, ["replay", source_id])
    assert diverged.exit_code == 1
    assert json.loads(diverged.output)["identical"] is False
