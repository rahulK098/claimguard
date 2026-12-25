<p align="center">
  <img src="assets/logo.png" alt="ClaimGuard logo" width="260">
</p>

<h1 align="center">ClaimGuard</h1>
<p align="center"><em>Safe Agents. Trusted Claims.</em></p>
<p align="center">Bounded · Observable · Replayable · Human-Approved</p>

> A bounded, observable, replayable multi-agent claims triage system — that never pays out without a human.

**Status:** in progress. The agent graph, its guards, the human gate, the orchestrator API, tracing and deterministic replay are built, with a scenario suite over every claim and an adversarial suite; the full graded 30-claim run is next. See [Build status](#build-status).

ClaimGuard is a supervised multi-agent graph that triages synthetic auto-insurance claims. The interesting part is not the agents; it is the control plane around them. It is designed to be:

- **Bounded** — a per-claim budget ceiling, step ceiling and loop guard are enforced in code, not in a prompt.
- **Observable** — every node transition, LLM call and tool call is a span in Jaeger and a row in a step log.
- **Replayable** — every LLM request/response is recorded; any run can be replayed deterministically to the same terminal state.
- **Never autonomous over money** — a payout recommendation parks the run until a human approves it over HTTP, and the (mocked) claims system rejects any write that does not carry a valid approval token.

## Quick start

```bash
cp env.example .env             # fill in at least one LLM provider's credentials
docker compose up --build
curl http://localhost:8000/healthz
curl http://localhost:8001/healthz
open http://localhost:16686      # Jaeger UI
```

Then submit a claim, and approve it once it parks at the human gate:

```bash
curl -X POST "localhost:8000/claims?wait=true" -H 'content-type: application/json' -d '{"fixture_id":"CLM-003"}'
curl -X POST localhost:8000/claims/CLM-003/approve -H 'content-type: application/json' -d '{"actor":"you"}'
curl localhost:8001/claims/CLM-003    # the claims system now holds the decision
curl localhost:8000/claims/CLM-003/trace   # the whole run as JSON, with a link to it in Jaeger
```

Or without Docker: `uv sync`, then `uv run claimguard batch --category clean --decide` runs the 10 clean claims with the mock claims system in-process.

ClaimGuard talks to whichever LLM provider is configured — Azure OpenAI, Anthropic, OpenRouter, Groq, Gemini, DeepSeek, or local Ollama — with automatic fallback across every provider that has credentials set. See `env.example` for the full list.

## Build status

| Phase | Status |
|---|---|
| 0 — Project, Docker, health checks | done |
| 1 — Typed schemas, 30 synthetic claims, pricing table | done |
| 2 — Mock claims system with HMAC-gated decisions | done |
| 3 — Multi-provider LLM client with recording, replay and fake clients | done |
| 4 — LangGraph supervisor, ceilings in code, human approval gate | done |
| 5 — Orchestrator API and batch runner | done |
| 6 — OpenTelemetry spans for every node, LLM call and tool call | done |
| 7 — Deterministic replay and adversarial scenario suite | done |
| 8 — Full 30-claim run with accuracy and cost report | planned |

## License

MIT — see [LICENSE](LICENSE).
