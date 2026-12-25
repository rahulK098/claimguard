"""OpenTelemetry spans and the JSON trace export, against the real graph and
the real mock claims system (in-process), with only the LLM scripted.

Spans are read back from the session's in-memory exporter (tests/conftest.py).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import httpx
import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from typer.testing import CliRunner

from claimguard import cli
from claimguard.api.app import create_app
from claimguard.config import Settings
from claimguard.fixtures import load_fixture_by_id
from claimguard.graph.runner import ClaimRunner
from claimguard.llm.client import ProviderCallError
from claimguard.llm.fake import FakeClient
from claimguard.llm.fallback import FallbackLLMClient
from claimguard.schemas.approval import ApprovalDecision, ApprovalRequest
from claimguard.schemas.claim import ClaimInput
from claimguard.tools.claims_system import ClaimsSystemClient
from tests.integration.llm_scripts import CLAIM_ID, _extraction, _script


def _claim(settings: Settings) -> ClaimInput:
    return ClaimInput.from_fixture(load_fixture_by_id(settings.fixtures_dir, CLAIM_ID))


def _named(spans: Sequence[ReadableSpan], name: str) -> list[ReadableSpan]:
    return [s for s in spans if s.name == name]


def _one(spans: Sequence[ReadableSpan], name: str) -> ReadableSpan:
    found = _named(spans, name)
    assert len(found) == 1, f"{name}: {[s.name for s in spans]}"
    return found[0]


def _parent_of(span: ReadableSpan, spans: Sequence[ReadableSpan]) -> ReadableSpan:
    assert span.parent is not None, f"{span.name} has no parent"
    return next(s for s in spans if s.context.span_id == span.parent.span_id)


@pytest.fixture
async def runner(
    settings: Settings, claims_system_client: ClaimsSystemClient
) -> AsyncIterator[ClaimRunner]:
    llm = FakeClient(_script(), cost_usd_per_call=0.01)
    async with ClaimRunner(settings, llm=llm, claims=claims_system_client) as r:
        yield r


async def test_a_run_is_one_trace_of_nodes_llm_calls_and_tool_calls(
    runner: ClaimRunner, settings: Settings, spans: InMemorySpanExporter
) -> None:
    run = await runner.start(_claim(settings))
    recorded = spans.get_finished_spans()

    root = _one(recorded, "claim.run")
    assert root.parent is None  # its own trace, not a child of whoever called it
    assert root.attributes is not None
    assert root.attributes["claimguard.run_id"] == run.run_id
    assert root.attributes["claimguard.status"] == "awaiting_approval"
    assert {s.context.trace_id for s in recorded} == {root.context.trace_id}
    assert run.trace_id == format(root.context.trace_id, "032x")  # stored on the row

    for node in ("extractor", "investigator", "reviewer"):
        assert _parent_of(_one(recorded, f"graph.node.{node}"), recorded) is root

    calls = _named(recorded, "llm.call")
    assert [_parent_of(c, recorded).name for c in calls] == [
        "graph.node.extractor",
        "graph.node.investigator",
        "graph.node.reviewer",
    ]
    attrs = calls[0].attributes
    assert attrs is not None
    assert attrs["gen_ai.system"] == "fake"
    assert attrs["claimguard.cost_usd"] == pytest.approx(0.01)
    assert "gen_ai.usage.input_tokens" in attrs

    policy = _one(recorded, "tool.claims_system.get_policy")
    assert _parent_of(policy, recorded).name == "graph.node.investigator"
    assert policy.attributes is not None
    assert policy.attributes["http.response.status_code"] == 200


async def test_the_claims_system_joins_the_trace(
    runner: ClaimRunner, settings: Settings, spans: InMemorySpanExporter
) -> None:
    await runner.start(_claim(settings))
    recorded = spans.get_finished_spans()

    tool = _one(recorded, "tool.claims_system.get_policy")
    server = [
        s
        for s in recorded
        if s.name.startswith("GET /policies/")
        and s.parent is not None
        and s.parent.span_id == tool.context.span_id
    ]
    assert server, "the claims system's server span should be a child of the tool span"
    assert server[0].context.trace_id == tool.context.trace_id
    assert not [s for s in recorded if s.name.endswith((" http send", " http receive"))]


async def test_the_human_decision_continues_the_same_trace(
    runner: ClaimRunner, settings: Settings, spans: InMemorySpanExporter
) -> None:
    run = await runner.start(_claim(settings))
    root = _one(spans.get_finished_spans(), "claim.run")
    parked_gate = _one(spans.get_finished_spans(), "graph.node.human_gate")
    assert parked_gate.attributes is not None
    assert parked_gate.attributes["claimguard.parked_at_gate"] is True
    assert parked_gate.status.status_code is not StatusCode.ERROR  # a pause, not a failure

    spans.clear()
    await runner.decide(run.run_id, ApprovalRequest(decision=ApprovalDecision.APPROVE))
    recorded = spans.get_finished_spans()

    resume = _one(recorded, "claim.resume")
    assert resume.context.trace_id == root.context.trace_id
    assert resume.parent is not None and resume.parent.span_id == root.context.span_id
    writeback = _one(recorded, "graph.node.writeback")
    assert _parent_of(writeback, recorded) is resume
    assert _parent_of(_one(recorded, "tool.claims_system.submit_decision"), recorded) is writeback


async def test_a_failed_attempt_and_the_fallback_are_visible(
    settings: Settings, claims_system_client: ClaimsSystemClient, spans: InMemorySpanExporter
) -> None:
    down = FakeClient(_script(extractor=ProviderCallError("primary", "HTTP 429")))
    up = FakeClient(_script())
    llm = FallbackLLMClient([("primary", down), ("secondary", up)])
    async with ClaimRunner(settings, llm=llm, claims=claims_system_client) as runner:
        await runner.start(_claim(settings))
    recorded = spans.get_finished_spans()

    extractor_call = next(
        c
        for c in _named(recorded, "llm.call")
        if _parent_of(c, recorded).name == "graph.node.extractor"
    )
    providers = [
        s for s in _named(recorded, "llm.provider") if _parent_of(s, recorded) is extractor_call
    ]
    assert [p.attributes["gen_ai.system"] for p in providers if p.attributes] == [
        "primary",
        "secondary",
    ]
    assert providers[0].status.status_code is StatusCode.ERROR
    assert providers[1].status.status_code is not StatusCode.ERROR


async def test_an_llm_failure_is_marked_on_the_node_and_the_call(
    settings: Settings, claims_system_client: ClaimsSystemClient, spans: InMemorySpanExporter
) -> None:
    llm = FakeClient(_script(extractor=ProviderCallError("fake", "timeout")))
    async with ClaimRunner(settings, llm=llm, claims=claims_system_client) as runner:
        await runner.start(_claim(settings))
    recorded = spans.get_finished_spans()

    calls = _named(recorded, "llm.call")
    assert len(calls) == 2  # the attempt and its one retry
    assert all(c.status.status_code is StatusCode.ERROR for c in calls)
    node = _one(recorded, "graph.node.extractor")
    assert node.attributes is not None
    assert node.attributes["claimguard.llm_failure"]  # the typed failure kind
    terminate = _one(recorded, "graph.node.terminate")
    assert terminate.attributes is not None
    assert terminate.attributes["claimguard.terminal_reason"] == "llm_failure"


async def test_a_run_that_raises_marks_its_root_span(
    settings: Settings, spans: InMemorySpanExporter
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    down = ClaimsSystemClient("http://down", transport=httpx.MockTransport(refuse))
    llm = FakeClient(_script(extractor=_extraction()))
    async with ClaimRunner(settings, llm=llm, claims=down) as runner:
        await runner.start(_claim(settings))
    await down.aclose()
    recorded = spans.get_finished_spans()

    assert _one(recorded, "claim.run").status.status_code is StatusCode.ERROR
    assert _one(recorded, "tool.claims_system.get_policy").status.status_code is StatusCode.ERROR


# --- the JSON trace export -------------------------------------------------------------


async def test_the_trace_endpoint_exports_the_whole_run(
    settings: Settings, claims_system_client: ClaimsSystemClient
) -> None:
    app = create_app(settings, llm=FakeClient(_script()), claims=claims_system_client)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://api") as api:
            run = (await api.post("/claims?wait=true", json={"fixture_id": CLAIM_ID})).json()
            await api.post(f"/claims/{CLAIM_ID}/approve", json={"actor": "adjuster-7"})
            doc = (await api.get(f"/claims/{CLAIM_ID}/trace")).json()
            missing = await api.get("/claims/CLM-002/trace")

    assert doc["format"] == "claimguard.trace/v1"
    assert doc["run"]["run_id"] == run["run_id"]
    assert doc["run"]["trace_id"] == run["trace_id"]
    assert doc["jaeger_url"] == f"http://localhost:16686/trace/{run['trace_id']}"
    assert [s["node"] for s in doc["steps"]] == [
        "extractor",
        "investigator",
        "reviewer",
        "human_gate",
        "writeback",
    ]
    assert doc["steps"][0]["state_before"]["run_id"] == run["run_id"]
    assert [c["node"] for c in doc["llm_calls"]] == ["extractor", "investigator", "reviewer"]
    assert doc["llm_calls"][0]["request"] is not None
    assert [a["decision"] for a in doc["approvals"]] == ["approve"]
    assert doc["decision_of_record"]["payout_usd"] == 1600.0
    assert missing.status_code == 404


async def test_the_cli_writes_a_trace_file(
    runner: ClaimRunner, settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await runner.start(_claim(settings))
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    out = tmp_path / "traces" / "clm-001.json"

    result = CliRunner().invoke(cli.app, ["trace", run.run_id, "--out", str(out)])

    assert result.exit_code == 0, result.output
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["run"]["status"] == "awaiting_approval"
    assert len(doc["steps"]) == 3
    assert CliRunner().invoke(cli.app, ["trace", "run-nope"]).exit_code == 2
