# LiteLLM Router

A LiteLLM custom-provider proxy that exposes a single model alias (`router-model`)
and transparently routes each request to either a cheap "lower" backend or a
quality "higher" backend, based on a fast heuristic + a small local "decider"
LLM classifier.

> **Status:** Proof of concept. The pieces are deliberately small so each one
> can be swapped out (different decider, different scoring rule, different
> backend pool). See [How it works](#how-it-works) below.

> **Read the write-up:** a longer, code-free explanation of the idea (with
> diagrams) is in [docs/medium-post.md](docs/medium-post.md) — intended for
> a Medium / blog audience. This README focuses on running the code.

## How it works

### The problem

Frontier models (Opus, GPT-4-class) are good at everything but expensive and
slow. Small models (Haiku, gpt-4o-mini, Llama-8B) are cheap and fast but miss
on harder requests. A user-facing app rarely knows in advance which tier a
given request actually needs, so a common pattern is:

1. Send everything to the expensive model — wastes money on trivial prompts.
2. Send everything to the cheap model — quality regressions on hard prompts.
3. **Route per request** — pay the smart-model price only when the request
   needs it.

This repo implements option 3 as a drop-in OpenAI/Anthropic-compatible proxy.

### Three-stage decision pipeline

For every incoming chat request the router runs this pipeline and picks
**one** backend before any expensive call is made:

```
              ┌──────────────────────────┐
 request ───▶ │ 1. Heuristic short-circuit│ ──── confident? ──▶ pick backend
              └──────────────┬────────────┘
                             │ ambiguous
                             ▼
              ┌──────────────────────────┐
              │ 2. Decider LLM (local)   │ ──── LOW/HIGH? ────▶ pick backend
              └──────────────┬────────────┘
                             │ unparseable / failed
                             ▼
              ┌──────────────────────────┐
              │ 3. Bias fallback         │ ───────────────────▶ pick backend
              └──────────────────────────┘
```

**Stage 1 — Heuristic ([decision.py](llm_router/decision.py))**
Cheap regex / length / keyword rules that handle the easy ~60–80% of traffic
without any LLM call at all:

| Signal                                                         | Decision | Label                |
| -------------------------------------------------------------- | -------- | -------------------- |
| Code fence, function def, SQL, XML/HTML tags                    | `higher` | `heuristic-code`     |
| Input length ≥ `ROUTER_LONG_CHARS` (default 1500 chars)         | `higher` | `heuristic-long`     |
| Length ≤ `ROUTER_SHORT_CHARS` and matches greetings/trivial set | `lower`  | `heuristic-trivial`  |
| Short and contains no complexity keywords                       | `lower`  | `heuristic-short`    |
| Contains keywords like `architect`, `refactor`, `prove`, …      | `higher` | `heuristic-keyword`  |

Latency cost: a few microseconds of regex. No network call.

**Stage 2 — Decider LLM ([decision.py](llm_router/decision.py#L94))**
For ambiguous prompts we ask a small *local* model (e.g.
`ollama/qwen2.5:3b-instruct`) one classification question: emit a single
token, `LOW` or `HIGH`. The prompt is constrained with few-shot examples and
`max_tokens=4, temperature=0`. This is the same idea as "LLM-as-router"
papers (e.g. RouteLLM, AutoMix) but kept dirt-simple — a 3B model running on
your laptop costs essentially zero per call.

Latency cost: typically 50–200 ms on a local Ollama instance.

**Stage 3 — Bias fallback ([decision.py](llm_router/decision.py#L138))**
If the decider failed or returned garbage, we fall back to a configurable
bias (`ROUTER_BIAS=low|med|high`). `med` additionally peeks at input length
so very long prompts still escalate.

### Why three stages?

| Stage      | Cost    | Accuracy on easy prompts | Accuracy on hard prompts |
| ---------- | ------- | ------------------------ | ------------------------ |
| Heuristic  | ~0      | high                     | low                      |
| Decider    | ~0¢     | high                     | medium–high              |
| Bias       | ~0      | medium                   | medium                   |

We pay the *cheapest* signal that can answer confidently. Most requests
short-circuit at stage 1; only the genuinely ambiguous middle hits the
decider; stage 3 only fires when stage 2 is unavailable.

### Routing bias

`ROUTER_BIAS` lets the operator nudge the system without touching code:

- `low`  — prefer the cheap backend; weak escalation signals are downgraded.
- `med`  — balanced (default).
- `high` — prefer the quality backend; weak de-escalation signals are upgraded.

Strong signals (code, very long, clearly trivial) are always respected — bias
only changes behavior on borderline cases.

### Request flow end-to-end

```
client ──▶ LiteLLM proxy ──▶ MyCustomLLM (handler.py)
                                  │
                                  ├─▶ choose_backend(text)       (decision.py)
                                  ├─▶ litellm.acompletion(...)   (backends.py)
                                  └─▶ log_route(...)             (logs.py)
                                          │
                                          ▼
                                   dashboard.py (HTML view)
```

1. The proxy receives an OpenAI- or Anthropic-shaped request on any model
   name (we register a wildcard `*` entry in `config.yaml`).
2. The custom handler extracts the latest user-turn text for routing, but
   forwards the **full** payload (system prompt, prior turns, tools, etc.) to
   the chosen backend — only `model`, `api_key`, and `api_base` are
   overridden.
3. We use an allowlist of well-known OpenAI/Anthropic params when forwarding
   to avoid leaking proxy-internal objects into the upstream HTTP body.
4. Token usage and (best-effort) USD cost are pulled from the response via
   `litellm.completion_cost` and recorded in an in-memory ring buffer.
5. The dashboard renders the ring buffer as per-model summary + recent
   request rows + bar charts.

### What this POC does **not** do

- No persistence — logs live in memory and reset on proxy restart.
- No semantic caching — identical prompts re-hit the upstream.
- No quality feedback loop — we don't learn from outcomes; the decider's
  prompt is static.
- No cost-aware fallback — if the higher backend errors we just propagate;
  we don't retry on the cheap backend.
- The decider is a single small LLM; for production you'd likely use a
  fine-tuned classifier or a calibrated scorer (e.g. RouteLLM's BERT-style
  router) and benchmark accuracy on your own traffic.

## Layout

```
llm_router/            Python package
  settings.py          Typed config loaded once from environment
  backends.py          Sync/async LiteLLM calls for lower & higher backends
  decision.py          Heuristic + decider-LLM routing logic
  orchestrator.py      Picks a backend, runs the call, records telemetry
  logs.py              In-memory ring buffer of recent requests
  usage.py             Token/cost extraction from LiteLLM responses
  dashboard.py         HTML dashboard + LiteLLM proxy route registration
  handler.py           LiteLLM CustomLLM entrypoint (my_custom_llm)
config.yaml            LiteLLM proxy config (points at llm_router.handler)
examples/smoke_test.py Minimal OpenAI-client smoke test
```

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configure

Copy the example env file and fill in real values (kept out of git):

```bash
cp .env.example .env
```

Model identifiers are set in `config.yaml`; base URLs and API keys come from
`.env`. Recognized variables:

| Variable              | Purpose                                          |
| --------------------- | ------------------------------------------------ |
| `DECIDER_MODEL`       | Local classifier model (default Ollama qwen2.5)  |
| `DECIDER_BASE_URL`    | Decider endpoint, e.g. `http://localhost:11434`  |
| `LOWER_MODEL`         | Cheap/fast backend model id                      |
| `LOWER_BASE_URL`      | Lower backend base URL                           |
| `LOWER_API_KEY`       | Lower backend key (falls back to `OPENAI_API_KEY`) |
| `HIGHER_MODEL`        | Quality backend model id                         |
| `HIGHER_BASE_URL`     | Higher backend base URL                          |
| `HIGHER_API_KEY`      | Higher backend key (falls back to `ANTHROPIC_API_KEY`) |
| `ROUTER_BIAS`         | `low` \| `med` \| `high` (default `med`)         |
| `ROUTER_SHORT_CHARS`  | Short-input threshold for heuristic (default 60) |
| `ROUTER_LONG_CHARS`   | Long-input threshold for heuristic (default 1500) |
| `ROUTER_LOG_CAPACITY` | In-memory log ring size (default 1000)           |

## Run

```bash
litellm --config config.yaml --port 4000
```

The proxy listens on `http://localhost:4000` and exposes one OpenAI-compatible
model named `router-model`.

## Smoke test

```bash
python examples/smoke_test.py
```

## Dashboard

While the proxy is running, open:

```
http://localhost:4000/router-dashboard
```

It shows per-model summary (requests, tokens, USD cost, avg latency), bar
charts, and the 20 most recent requests with their token/cost breakdown.
Auto-refreshes every 10 seconds. The store is in-memory and resets on proxy
restart. Cost is computed via LiteLLM's pricing tables; models without a
registered price show "—".

## Extending the POC

A few easy next steps if you want to push this past POC:

- **Swap the decider** — replace `_ask_decider` in [decision.py](llm_router/decision.py)
  with a fine-tuned classifier (BERT/DistilBERT), a hosted classifier API,
  or a stronger small LLM. Keep the `LOW`/`HIGH` output contract.
- **Add more tiers** — generalize the `Backend` literal in
  [backends.py](llm_router/backends.py) and add `MEDIUM_MODEL` / per-tier
  prompts.
- **Persist logs** — replace the deque in [logs.py](llm_router/logs.py) with
  SQLite or Postgres so dashboards survive restarts and you can compute
  longitudinal cost.
- **Semantic cache** — wrap `acall` to check a vector store of recent
  prompt→response pairs before hitting the upstream.
- **Quality feedback** — log per-request thumbs-up/down from the client and
  use it to A/B different decider prompts or to retrain a classifier.
