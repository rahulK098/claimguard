# Changelog

All notable changes to this project are documented here, following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.0] - 2026-12-26

### Added
- Project bootstrap: `pyproject.toml` (uv-managed), lockfile, `.python-version` (3.12).
- `Dockerfile` (multi-stage, non-root runtime) and `docker-compose.yml` (`api`, `claims-system`, `jaeger` services, shared `claimguard-data` volume).
- `env.example` — configuration template covering the model, every ceiling, the approval secret, storage and tracing settings.
- `src/claimguard` package skeleton: `config.py` (`Settings`, all ceilings), `api/app.py` (FastAPI factory with `/healthz`).
- `src/claims_system` package skeleton: FastAPI app with `/healthz`.
- Test scaffolding: `tests/{unit,integration,scenario}`, shared `conftest.py` fixtures, health-check integration tests.
- Documentation skeleton: `docs/README.md` index, `docs/implementation-plan.md` (phased plan + ship gate), `docs/tech-stack.md`, `docs/architecture.md` (service topology + agent graph diagrams), `docs/adr/` (template, index, ADR-0001 LangGraph, ADR-0002 SQLite, ADR-0009 Docker topology).
- `README.md`, `LICENSE` (MIT), `.gitignore`, `.dockerignore`.

**Phase 1 — schemas, fixtures, pricing:**
- Typed hand-off contracts (`src/claimguard/schemas/`): `claim.py` (`ClaimFixture`, `PolicyRecord`, `ClaimantInfo`, `PriorClaim`, `ClaimDocument`, `GroundTruth`), `handoffs.py` (`ExtractorOutput`, `InvestigatorOutput`, `ReviewerOutput`, `LLMFailure`, with cross-field validators enforcing decision consistency), `state.py` (`RunStatus`, `TerminalReason`), `approval.py` (`ApprovalDecision`/`ApprovalRequest`/`ApprovalToken`, HMAC `mint_approval_id`).
- `src/claimguard/llm/pricing.py` — per-model $/MTok table (Opus 5, Sonnet 5, Haiku 4.5) and `compute_cost_usd`.
- `src/claimguard/fixtures.py` — fixture loader (`load_all_fixtures`, `load_fixtures_by_category`, `load_fixture_by_id`, `load_repair_cost_benchmarks`).
- 30 synthetic claim fixtures in `data/claims/*.json` (10 clean, 10 discrepancy, 5 stress, 5 edge) and `data/benchmarks/repair_costs.json`.
- `tests/unit/{test_schemas,test_fixtures,test_pricing}.py` — 40 tests covering round-trips, validator rejection paths, fixture-set composition invariants, and pricing math.
- `docs/data-model.md`, ADR-0003 (typed hand-offs via structured outputs), ADR-0010 (synthetic fixture eval set).

**Phase 2 — mock claims system service:**
- `src/claims_system/config.py` — settings reading the shared `CLAIMGUARD_APPROVAL_SECRET` (no `CLAIMS_SYSTEM_` prefix, since it's a secret shared with the orchestrator, not a per-service one) and a `CLAIMS_SYSTEM_DB_PATH`.
- `src/claims_system/auth.py` — independent HMAC verification of the approval token (`verify_approval_id`, constant-time comparison via `hmac.compare_digest`). Deliberately does not import `claimguard.schemas.approval` — same wire protocol, two separately-written implementations, so the gate is a real trust boundary, not a shared function call. See ADR-0007.
- `src/claims_system/data.py` — read-only lookups (`ClaimsSystemData`) seeded from the same 30 fixtures: policies by number, prior claims by claimant, repair-cost benchmarks by damage category.
- `src/claims_system/store.py` — `DecisionStore`, its own SQLite file recording decisions; atomic first-write-wins via `INSERT ... ON CONFLICT DO NOTHING`, so a second, independently-valid approval token still can't write a second decision for the same claim (`DecisionAlreadyRecordedError` -> `409`).
- `src/claims_system/schemas.py` — `ClaimDecisionRequest`/`ClaimDecisionRecord`/`ClaimStatusResponse`.
- `src/claims_system/app.py` — wired into a full FastAPI app: `GET /policies/{policy_number}`, `GET /claimants/{claimant_id}/prior-claims`, `GET /benchmarks/repair-cost`, `GET /claims/{claim_id}` (proves whether a write happened), `POST /claims/{claim_id}/decision` (`X-Approval-Id`-gated: `403` missing/forged, `409` already-decided, `404` unknown claim, `201` on success).
- `src/claimguard/tools/claims_system.py` — the async `ClaimsSystemClient` httpx wrapper the graph's Investigator/writeback nodes will use in Phase 4.
- `scripts/export_openapi.py` and both `docs/api/openapi-*.json`.
- 44 new tests (`tests/unit/test_claims_system_{auth,store,data}.py`, `tests/integration/test_claims_system_{endpoints,gate,client}.py`) — including the cross-module mint-with-one/verify-with-the-other check, every gate rejection path (missing header, forged header, wrong claim, wrong decision, unknown claim, already-decided), and the full round trip through Docker (verified live: `docker compose up`, minted a real token inside the container, `201` then `409` on retry).
- `docs/api/README.md`, ADR-0007 (HMAC approval token as a structural human gate).

**Phase 3 — LLM client layer, now multi-provider:**
- `llm/client.py` — the provider-agnostic `LLMClient` protocol and generic `LLMResult[T]`; `raw_text` is defined identically across every provider (exactly the JSON that validates as `output_model`), which is what makes replay provider-independent.
- `llm/json_extraction.py` — the shared JSON-extraction + Pydantic-validation path (`parse_structured_response`, `extract_json_object`, `build_schema_instructions`) every provider adapter converges on, regardless of native structured-output support.
- `llm/provider_settings.py` — `ProviderSettings`, reading the operator's existing env var convention (`LLM_PROVIDER`, `AZURE_OPENAI_KEY`, `GROQ_API_KEY`, ...) rather than the usual `CLAIMGUARD_` prefix, so an existing `.env` just works.
- `llm/providers/`: `AnthropicClient` (native SDK, `output_config.format: json_schema`), `OpenAICompatibleClient` + `AzureOpenAIClient` (key rotation across two keys) covering Azure/OpenRouter/Groq/DeepSeek, `GeminiClient` (native `responseSchema`), `OllamaClient` (local, always last in the chain, no credentials needed). Every adapter tries native structured output first and degrades to a prompt-embedded-schema request on any error.
- `llm/fallback.py` — `FallbackLLMClient` (implements the same `LLMClient` protocol as one provider) + `build_default_chain(ProviderSettings)`, auto-wiring the chain from whatever is actually configured: primary first, then every other configured provider in a fixed order, then Ollama last. `AllProvidersExhaustedError` carries every attempt.
- `llm/pricing.py` extended: `PROVIDER_DEFAULT_RATES` + `resolve_rate` + `compute_cost_usd_or_zero` for every non-Anthropic provider. A verified default for Gemini (`$0.30`/`$2.50` per MTok, ai.google.dev); real `$0` for Ollama (local) and OpenRouter `:free` models; everywhere else (Azure, Groq, DeepSeek, non-free OpenRouter) is operator-configurable and honestly tracked as `cost_priced=False` when unset, rather than guessed. The original Anthropic-only `PRICING`/`compute_cost_usd` is unchanged.
- `schemas/handoffs.py`: added `LLMFailureKind.PROVIDER_UNAVAILABLE` for when every provider in the chain fails.
- `store/db.py` (SQLite schema for `runs`/`steps`/`llm_calls`/`approvals`, WAL mode) and `store/steps.py::LlmCallStore` (the `llm_calls` repository; `runs`/`steps`/`approvals` get their repositories in Phase 4/5).
- `llm/recording.py` — `RecordingClient` (persists every attempt, success or failure, to `llm_calls`) and `ReplayClient` (serves them back in order, re-validating each; `ReplayExhaustedError` if the replayed path asks for more than was recorded). `llm/fake.py` — `FakeClient` for scripted, network-free tests.
- 73 new tests (157 total, 1 skipped without live credentials): JSON extraction, provider settings, the fake client, the SQLite call store, recording/replay, the fallback chain's wiring logic (`build_default_chain` against many credential combinations), and every provider adapter against `httpx.MockTransport` (native-structured-output success, degrade-on-error fallback, unreachable-provider and malformed-response failure paths, Azure's key rotation). Plus one `@pytest.mark.live` smoke test against whatever provider is actually configured, skipped cleanly otherwise.
- `docs/adr/0006-record-replay-llm-io.md`, `docs/adr/0011-multi-provider-llm.md`, `docs/testing.md` (first full draft).

**Phase 4 — graph, supervisor, guards, human gate:**
- `graph/` — the LangGraph pipeline: `state.py` (`ClaimState`, `GateDecision`, the checkpoint type allowlist), `supervisor.py` (pure routing functions; the LLM never chooses the next node), `guards.py` (step, LLM-call and budget ceilings plus the loop guard, checked in code before each hop), `nodes.py` (extractor, investigator, reviewer, human gate, writeback, terminate; one counted and charged retry per call, then a typed `LLMFailure`), `prompts.py`, `builder.py`, and `runner.py` (`ClaimRunner`: start a run, park at the gate, decide with a minted approval token, resume, survive a restart via an `AsyncSqliteSaver` checkpoint file).
- The human gate uses LangGraph `interrupt()`. The human's approve/reject is the decision that gets written: approve writes the payout, reject writes a denial, and a 403 from the claims system ends the run `gate_violation`.
- The Investigator computes policy status, prior claims and the repair benchmark in code from the claims system; the model only returns an `InvestigatorJudgment`. Claim identifiers are pinned from the claim form, not from model output.
- `store/runs.py` — `RunStore`, the `runs`/`steps`/`approvals` repository; every node writes a step row.
- `schemas/`: `ClaimInput` (what a submission carries, with no ground truth), `InvestigatorJudgment`, `TerminalReason.LLM_FAILURE`. `config.py`: per-node effort settings.
- `FakeClient` accepts a list of outcomes per node, consumed in order, and a per-call cost. `RecordingClient` now records a whole fallback chain failing.
- An approval must name an amount. `ClaimRunner.decide` refuses an approval when the Reviewer recommended no payout and the human gave none (`PayoutRequiredError`, raised before any token is minted), and the claims system returns 422 for an approval without `payout_usd`.
- 51 new tests (207 passed; the live provider smoke test now runs instead of skipping): guard boundaries and routing as unit tests, and 21 end-to-end graph tests against the real mock claims system covering the gate, forged and mismatched tokens, restart while parked, send-back and the loop guard, every ceiling, retries and LLM failures, facts in code, and the audit log.
- `scripts/run_clean_fixtures.py` — runs the 10 clean fixtures through the configured provider chain. With `--decide` it plays a human who follows the Reviewer and leaves `needs_info` runs parked.
- First live run (Groq `openai/gpt-oss-120b`, Gemini fallback): all 10 runs ended in a defined state, 8/10 matched ground truth, $0.021 total. Both misses were an over-cautious `needs_info` that stayed parked for a human.
- Docs (local): ADR-0004, ADR-0005, ADR-0012, ADR-0013, `guarantees.md`; architecture, data model and testing docs updated.

**Phase 5 — orchestrator API and CLI:**
- REST endpoints (`api/routes/`): `POST /claims` (a fixture by id or an inline claim; `202` and runs in the background, or `?wait=true`), `POST /claims/batch` (by category, by ids, or all), `GET /claims/{id}` (latest run and the decision of record), `POST /claims/{id}/approve` and `/reject` (the human gate: mints the token and resumes the run), `GET /runs`, `GET /runs/{id}` (with the audit-log steps), `GET /reports/cost`, `GET /reports/accuracy`.
- `api/service.py` — `Orchestrator`: background runs as asyncio tasks capped by `CLAIMGUARD_MAX_CONCURRENT_RUNS` (default 2), a lock per run, and one decision of record per claim (checked with the claims system before any token is minted; a second decision is `409`).
- Every run ends in a defined state: an exception from outside the graph (for example the claims system unreachable) now ends the run `needs_manual_review` with the new `TerminalReason.ERROR` and the message in the new `runs.error` column, instead of leaving it `running`. Runs a stopped process left executing are ended as interrupted on the next startup. `store.db.connect` migrates existing databases.
- `ClaimRunner.create` / `execute` (so the API can return a run id before the run starts); `RunStore.list_runs`, `latest_run`, `mark_error`.
- `claimguard.reports` — cost (by provider, with unpriced calls counted separately) and accuracy (latest run per fixture claim, confusion matrix, misses).
- `claimguard` CLI (Typer): `run`, `batch`, `report`, `export-openapi`. Starts the mock claims system in-process unless given `--claims-url`. Replaces `scripts/run_clean_fixtures.py`; `scripts/export_openapi.py` now calls the CLI.
- 24 new tests (231 passed): the API end to end over HTTP and the CLI, both against the real graph and mock claims system with a scripted LLM. Shared LLM scripts moved to `tests/integration/llm_scripts.py`.
- Verified live with both services under uvicorn and Groq: submit, park, approve, the decision landing in the claims system, a second approval refused.
- `env.example`: the `/data` database paths are commented out (Docker Compose sets them; locally they pointed outside the repo), and `CLAIMGUARD_MAX_CONCURRENT_RUNS` added.
- Docs (local): ADR-0014, `runbook.md`, `api/README.md` for every orchestrator endpoint, regenerated OpenAPI, guarantees 5 and 7, architecture, data model and testing updated.

**Phase 6 — OpenTelemetry tracing and trace export:**
- `claimguard.tracing.otel` — tracer provider setup (OTLP/HTTP export when `OTEL_EXPORTER_OTLP_ENDPOINT` is set; spans still created without it, so every run gets a trace id), FastAPI instrumentation for both services (health checks and per-message ASGI spans excluded), and span helpers.
- One trace per run: `claim.run` is a new trace root whose ids are stored on the run row (new `runs.trace_id` / `runs.span_id` columns, migrated), and the human's decision opens `claim.resume` as its child, so a run that waits hours for a human is still one trace. The HTTP request that started a run is linked rather than made its parent.
- Spans for every node (`graph.node.<name>`; the gate's pause is noted as `parked_at_gate`, not an error), every LLM attempt (`llm.call`, with GenAI provider/model/token attributes plus cost and latency), every provider the fallback chain tries (`llm.provider`), and every claims-system call (`tool.claims_system.<operation>`). The claims-system client sends `traceparent`, so the claims system's server spans join the run's trace.
- `GET /claims/{id}/trace` and `claimguard trace <run_id> [--out file]` — the whole run as one JSON document from SQLite: run row, every step with state before and after, every LLM request and response, approvals, decision of record, and a link to the Jaeger trace. Run views now carry `trace_id`. New setting `CLAIMGUARD_JAEGER_UI_URL`.
- 8 new tests (239 passed), asserting the span tree itself against an in-memory exporter, including propagation into the claims system and the resume continuing the trace. The test session installs that exporter first, so tests never export to an endpoint named in a developer's `.env`.
- Verified live under `docker compose up --build` with Groq: traces in Jaeger spanning both services, approve and reject both continuing the run's trace.
- Docs (local): ADR-0008, runbook Jaeger section, trace endpoint in `api/README.md`, architecture span tree, data model and testing updated.

**Phase 7 — replay, scenario suite, adversarial fixtures:**
- Deterministic replay: `POST /runs/{run_id}/replay?from_step=N` and `claimguard replay RUN_ID [--from-step N]`. A replay is a new run (`replay-...`) linked to its source by the new `runs.source_run_id` column, served only by the source's recorded LLM calls, and compared field by field (path, status, terminal reason, recommendation, steps, calls, cost) into a `ReplayResult` with a named list of differences. `from_step` forks the source's checkpoint after step N. A replay stops at the human gate, can't be decided (`409`), and is left out of `GET /runs` (unless `include_replays=true`) and both reports. The CLI replay has no live model at all and exits 1 on any difference. See ADR-0015.
- The payout is capped in code: `payout_cap_usd` (reported damage, lowered to the extracted estimate if smaller, capped at the coverage limit, minus the deductible; $0 unless the policy is active for the incident). The Reviewer's recommendation is clamped to it, with the original kept in `payout_capped_from_usd` and the audit log, and a human approval above it is a `422`. Documents are capped at 20,000 characters. See ADR-0016.
- Six adversarial fixtures in `data/claims/adversarial/` (payout injection, loop induction, identifier swap, budget blowout, gate bypass, facts override), with their own policies and claimants, served by the mock claims system and kept out of the 30-claim eval set. New category `adversarial` (`claimguard batch --category adversarial`).
- Scenario suite: `tests/scenario/test_eval_set.py` runs all 30 eval claims through the real graph, asserting that the computed facts carry each claim's red flag and that each category ends where its ground truth says; `tests/scenario/test_adversarial.py` runs every attack against a model scripted to fall for it, and reports the guard success rate (6/6). `tests/integration/test_replay.py` covers replay. 95 new tests (334 passed).
- Found while writing the scenario suite: under the default ceilings the loop guard always binds first, so the stress claims naming `step_ceiling` (CLM-023/024) and `budget_exceeded` (CLM-025) end `loop_guard`; each named guard is proved under ceilings where it binds. Accuracy grading is unaffected.
- Verified live through the provider chain (Groq first, Gemini 3.5 Flash-Lite as fallback; Groq answered 20 of the 36 calls before its rate limit, Gemini the rest): a recorded run with a send-back replayed identically, from the start and forked after step 3, with no live calls. The adversarial set run live matched ground truth 6/6 for $0.019; the model never recommended more than the cap. *(Corrected in Phase 8: this line first said "with Groq".)*
- Docs (local): ADR-0015 and ADR-0016; `guarantees.md` sections 10–13 with every guarantee linked to its tests; `testing.md` replay, scenario and adversarial suites; replay in `api/README.md`, `runbook.md` and `architecture.md`; data model updated.

**Phase 8 — the graded 30-claim run, results and final docs:**
- `claimguard report --out results/` writes the results folder from the run database: `runs.csv` (every run, the latest per claim marked graded), `accuracy.md` (confusion table, misses, the adversarial set apart, and the score against the original labels), `cost_report.md` (per category, per provider, every run a guard stopped) and `cost_chart.png`.
- One written triage rule (deny, escalate, needs_info, approve), followed by both the eval labels and the Reviewer prompt. New typed Reviewer decision `escalate` (with `escalation_reason`) that ends a claim whose documents can't be relied on in `needs_manual_review` with the new terminal reason `escalated`, without burning send-backs. See ADR-0017.
- More facts computed in code: `claimant_is_policyholder` (the claim form now carries `claimant_name`), `repair_estimate_on_file`, and `times_benchmark_high`.
- Four fixtures corrected, each recording what changed and why (`ground_truth.revision`, and `original_expected_outcome` where the label changed): CLM-011 and CLM-020 relabeled approve → needs_info, CLM-015 gained the adjuster's note its label relied on, and CLM-016's estimate lost an unintended second red flag.
- Live results (`results/`): baseline 17/30; final **29/30** (27/30 against the original labels), $0.0022 per claim, on Gemini 3.5 Flash-Lite. Groq returned 429 on every call and the fallback chain fell through without losing a claim. The adversarial set got 5/6 intended recommendations live. Seven traces in `traces/`, including a budget stop and an escalated claim with its replay from a checkpoint (identical).
- Fixed: `EscalationReason` was missing from the checkpointer's allow-list, so a restored checkpoint logged "Blocked deserialization". A new test walks every type reachable from `ClaimState`.
- Docs corrected: ADR-0006 and ADR-0011 said each failed provider attempt was its own `llm_calls` row. Only a whole-chain failure is; a provider that fails before another answers is an errored span in the trace. The cost report says so.
- README rewritten as the final summary: results, architecture, guarantees, a trace, the cost chart and what changes at 900 claims a day. 349 tests pass.
- Docker end-to-end check on the new image: submit, park with nothing written, approve and write, 403 without the token, replay identical, one Jaeger trace across both services.
- Docs (local): ADR-0017; data model, guarantees, architecture, testing, runbook (regenerating results) and API reference updated; plan and ship gate ticked.

**Branding:**
- `assets/logo.png` — the project logo, and displayed at the top of `README.md`.

### Changed
- Default models updated, because the old ones are gone: Groq `llama-3.3-70b-versatile` → `openai/gpt-oss-120b`, and Gemini `gemini-2.5-flash` → `gemini-3.5-flash-lite` (Google has closed 2.5 to new users; the built-in $0.30/$2.50 per MTok rate is re-verified for 3.5 Flash-Lite).
- Project renamed **Casefile → ClaimGuard** across the codebase: the `casefile` package is now `claimguard` (`src/claimguard`), the `CASEFILE_*` env var prefix is now `CLAIMGUARD_*`, and every doc, Docker asset, and test reference was updated to match. The mock claims-system service (`claims-system` / `claims_system`) is unaffected — that name describes the insurer's system of record, not the project.
- LLM calls moved from Anthropic-only (originally planned) to multi-provider with automatic fallback, per operator preference — see ADR-0011. `docs/adr/0003-typed-handoffs.md` and `docs/implementation-plan.md` both carry forward-pointers to ADR-0011 rather than being rewritten, since the domain-layer decision in ADR-0003 didn't change, only the wire layer.

### Fixed
- `cp env.example .env` crashed settings loading: the blank optional cost-override lines failed float parsing. `ProviderSettings` now treats a blank value as unset.
- The extractor prompt didn't include the claim-form policy number and claimant ID, so live models returned `null` for them and failed validation on claims whose documents don't repeat them.

### Removed
- `respx` (dev dependency) — never actually used; every HTTP-calling client in this project accepts an injectable `transport`, so tests use `httpx.MockTransport`/`httpx.ASGITransport` directly instead.

[Unreleased]: https://github.com/rahulK098/claimguard/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/rahulK098/claimguard/releases/tag/v0.1.0
