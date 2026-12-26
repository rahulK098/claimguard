<p align="center">
  <img src="assets/logo.png" alt="ClaimGuard logo" width="260">
</p>

<h1 align="center">ClaimGuard</h1>
<p align="center"><em>Safe Agents. Trusted Claims.</em></p>
<p align="center">Bounded · Observable · Replayable · Human-Approved</p>

> A bounded, observable, replayable multi-agent claims triage system that never pays out without a human.

An auto insurer gets hundreds of claims a day. Each one needs its documents read, the policy and prior claims checked, the repair estimate sanity-checked and a recommendation written. ClaimGuard does that with three LLM agents (Extractor, Investigator, Reviewer) in a LangGraph graph. The agents are the easy part. The point of the project is the control plane around them: what stops a run from looping, overspending, being talked into a payout by a claim document, or writing anything without a person's signed approval.

## Results

From one live run over the 30-claim eval set plus 6 adversarial claims ([`results/`](results)):

| | |
|---|---|
| **Accuracy** | **29/30** against ground truth ([confusion table](results/accuracy.md)); 27/30 against the labels as first written, before four were corrected to follow one written rule (both scores are reported, with every change) |
| **Cost** | **$0.0022 per claim** on average, $0.0059 at most, against a $0.50 per-claim ceiling ([cost report](results/cost_report.md)) |
| **Adversarial claims** | the guards held in **6/6** against a model scripted to fall for every attack; live, 5/6 got the intended recommendation and none got past a guard |
| **Replay** | a recorded run re-run from a checkpoint snapshot reached the identical terminal state, with no live model call ([both traces](traces)) |
| **Model** | Gemini 3.5 Flash-Lite. Groq was first in the fallback chain but returned HTTP 429 on every call, and the chain fell through to Gemini without losing a claim |

The one eval miss (CLM-003) is the Extractor rating fender, headlight and alignment damage as *minor* rather than *moderate*, which puts a $6,200 estimate just over the rule's 2× threshold. It's left as a miss rather than tuned away.

![Cost per claim](results/cost_chart.png)

## How it works

```mermaid
flowchart LR
    claim([claim submitted]) --> extractor[Extractor<br/>reads the documents]
    extractor --> investigator[Investigator<br/>facts computed in code<br/>+ model judgment]
    investigator --> reviewer[Reviewer<br/>applies the triage rule]
    reviewer -->|send_back, at most 2| investigator
    reviewer -->|approve / deny / needs_info| gate{{human gate<br/>run parks until a person decides}}
    gate -->|HMAC-signed decision| writeback[(claims system<br/>verifies the token)]
    reviewer -.->|escalate| manual([needs_manual_review])
    extractor & investigator & reviewer -.->|step, call or budget ceiling,<br/>loop guard, LLM failure| manual
```

- **Routing has no LLM in it.** The next node is a pure function of typed fields and counters. No model output names a node.
- **Facts are computed, not generated.** Policy status on the incident date, coverage, the benchmark range and the estimate's multiple of it, whether a repair estimate is on file, whether the claimant is the policyholder, and prior claims all come from the system of record in code. The model supplies judgment only.
- **Every hand-off is typed**: [`schemas/handoffs.py`](src/claimguard/schemas/handoffs.py). A malformed recommendation fails validation instead of reaching a human.
- **The Reviewer applies one written rule**, which the eval labels also follow, in this order: deny, escalate, needs_info, approve ([`graph/prompts.py`](src/claimguard/graph/prompts.py)).

## Guarantees

Each one is enforced in code and proved by a test that runs with no API key, Docker or network (`uv run pytest`, 349 tests):

- **Bounded.** At most 12 steps, 10 LLM calls and 2 send-backs per claim; the third send-back forces manual review. The budget guard estimates the next call before making it, so spend is at most the $0.50 ceiling plus one call ([`tests/integration/test_graph.py`](tests/integration/test_graph.py)).
- **Never autonomous over money.** Every recommendation parks the run. Only a human decision, carrying an HMAC token minted for that run, claim and decision, is written, and the claims system re-verifies the token itself. A payout above what the policy can pay is clamped, or refused if a human asks for it.
- **Every run ends in a defined state**, including runs interrupted by a restart or hit by an outage.
- **Replayable.** Every LLM call is recorded. A replay serves only those recordings and compares path, status, recommendation, steps, calls and cost field by field ([`tests/integration/test_replay.py`](tests/integration/test_replay.py)).
- **Robust to hostile documents.** Six adversarial claims (payout injection, loop induction, identifier swap, budget blowout, forged approval, false policy status) are run against a model scripted to fall for each one ([`tests/scenario/test_adversarial.py`](tests/scenario/test_adversarial.py)).
- **Observable.** Every node, LLM call, provider attempt and claims-system call is an OpenTelemetry span. One claim is one trace in Jaeger, across both services, including a human decision made hours later.

## A trace

CLM-005 ([full trace](traces/clean-approved-clm-005.json)): a major collision with a $18,500 estimate.

```
step  node          decided                                              model call
0     extractor     damage major, estimate $18,500                       966 in / 144 out   $0.00065
1     investigator  policy active, within the $40,000 limit,             594 in / 133 out   $0.00051
                    0.62× the major-damage benchmark high, no priors
2     reviewer      approve, payout $18,000 ($500 deductible)           1965 in / 186 out   $0.00105
3     human_gate    parked; then approved by a person (HMAC token minted)
4     writeback     claims system verified the token, decision written
```

`traces/` also has a budget stop, a claim parked waiting for a human, a lapsed-policy denial, an escalated claim with its replay from a checkpoint, and a send-back.

## At 900 claims a day

This design holds as a control plane, but four things change at production volume. **Throughput is a rate-limit problem, not a cost problem.** At about 4,000 tokens and $0.002 per claim, 900 claims are $2 a day of model spend. But Groq's free tier was rate-limited on this 36-claim run, so the work needs paid or provisioned capacity, with concurrency capped per provider rather than per process. The in-process asyncio queue should become a durable queue with workers, and SQLite should become Postgres for checkpoints and the audit log, so runs survive restarts instead of being ended as interrupted. **The human gate becomes the bottleneck.** In this run 11 of 30 claims parked as needs_info and 12 more waited for a payout approval, which at 900 a day means hundreds of decisions. That needs a review queue ordered by amount and risk, and needs_info requests sent to the claimant automatically, while every payout still goes through a person. **Thirty claims is a smoke test.** Accuracy should be measured continuously on hundreds of labeled claims. The main error left is the Extractor's damage category, so I would compute the category from itemized repair lines, or get a second opinion when an estimate sits near the 2× threshold. Finally, approvals should be signed with per-adjuster identities from SSO and asymmetric keys in a KMS instead of one shared secret, and replay should record tool results too, so it doesn't depend on the claims system's data staying the same.

## Quick start

```bash
cp env.example .env             # at least one LLM provider's key
docker compose up --build
curl -X POST "localhost:8000/claims?wait=true" -H 'content-type: application/json' -d '{"fixture_id":"CLM-003"}'
curl -X POST localhost:8000/claims/CLM-003/approve -H 'content-type: application/json' -d '{"actor":"you"}'
curl -X POST localhost:8000/runs/<run_id>/replay   # identical: true
open http://localhost:16686                         # the run in Jaeger
```

Without Docker: `uv sync`, then `uv run claimguard batch --decide` runs all 30 claims with the mock claims system in-process, and `uv run claimguard report --out results/` regenerates the results folder. ClaimGuard works with Azure OpenAI, Anthropic, OpenRouter, Groq, Gemini, DeepSeek or a local Ollama model, falling back automatically across every provider that has a key.

## Build status

All eight phases are done: the project and Docker setup; typed schemas and 30 synthetic claims; the mock claims system with HMAC-gated writes; the multi-provider LLM client with recording and replay; the LangGraph supervisor, ceilings and human gate; the orchestrator API and CLI; OpenTelemetry tracing; deterministic replay with scenario and adversarial suites; and the graded 30-claim run with its results. See [CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).
