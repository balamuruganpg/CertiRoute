# CertiRoute — Architecture

> Status: design document (pre-alpha). Everything marked **(MVP)** is in scope for the first release; **(stretch)** is not.
> Model names, prices and dataset sizes are placeholders configured in `configs/`, not hard-coded assumptions.

## 1. Goals and non-goals

**Goals**

1. Expose an **OpenAI-compatible** `/v1/chat/completions` endpoint (streaming and non-streaming) that sits in front of two or more upstream LLMs.
2. For each request, choose a **cheap** or **strong** model so that the expected quality loss versus always using the strong model is **≤ ε**, with ε set by the operator (or the client, from a pre-calibrated grid).
3. Make the guarantee **auditable**: every calibration is a versioned, immutable artifact; every response says which calibration produced the routing decision.
4. Behave like a real gateway: bounded overhead, safe failure modes, structured logs, metrics, load-tested.

**Non-goals (MVP)**

- Per-prompt guarantees (the guarantee is marginal; see §2.3).
- Tool, vision, audio and multi-turn agentic requests are outside the calibrated scope. Auto routing sends them to strong. Both tiers accept only supported text completion responses and reject tool-call responses.
- Training or fine-tuning the LLMs themselves.
- Multi-tenant billing, SSO, or a production control plane.

## 2. Core idea (formal setup)

### 2.1 Definitions

| Symbol | Meaning |
|---|---|
| `X` | A request (messages + generation params). |
| `M_c`, `M_s` | Cheap and strong models, decoded at fixed settings (temperature 0 for calibration/eval). |
| `q(X, Y) ∈ [0,1]` | Quality score of output `Y` (verifiable correctness, or a judge-derived score). |
| `s(X) ∈ [0,1]` | Router score: estimated probability that the cheap model is "good enough". |
| `λ` | Escalation threshold for the score rule. Cheap routing requires `s(X) > λ`. Larger λ ⇒ more escalation. |
| `L(X; λ)` | `1{s(X) > λ} · max(0, q(X, M_s(X)) − q(X, M_c(X)))` — regret of routing cheap, versus always-strong. |
| `R(λ)` | `E[L(X; λ)]` — expected quality regret. |

In the gateway, a valid artifact and an in-scope request are prerequisites for
calibrated cheap routing. The artifact also records feature vectors whose
calibration rows all had zero regret. An unseen prompt with one of those vectors
routes strong with `feature_collision` when its score would otherwise route it cheap.

Properties we rely on:

- `L(X; λ)` is **non-increasing** in λ (more escalation never increases regret).
- `L` is **bounded** in `[0, B]` with `B = 1`.
- `L` is **right-continuous** in λ. This is why the rule uses a strict `>`: with `≥` the indicator would be left-continuous and the CRC assumptions would not hold exactly.
- `L(X; 1) = 0` for every `X` because `s ≤ 1`, so λ = 1 (always strong) is always a feasible fallback.

### 2.2 Calibration rule (conformal risk control)

Given `n` exchangeable calibration points `(s_i, regret_i)` where `regret_i = max(0, q_strong_i − q_cheap_i)`:

```
λ̂ = inf { λ ∈ [0,1] :  n/(n+1) · R̂_n(λ) + B/(n+1)  ≤  ε }
R̂_n(λ) = (1/n) · Σ_i  regret_i · 1{ s_i > λ }
```

Guarantee (Angelopoulos et al., *Conformal Risk Control*): if a fresh test point is exchangeable with the calibration points, `E[L_{n+1}(λ̂)] ≤ ε`. The expectation is over the calibration sample and the test point.

The implementation compares the sum of selected positive regrets with
`(n + 1) * epsilon - B` using the exact values of the supplied floats. Equality
is feasible. If that exact empty-selection term is already negative, no cutoff
is feasible and the result is 1, even when `float(B / (n + 1))` is not strictly
above epsilon. With no positive loss to place, the zero-regret floor remains
the float value of `B / (n + 1)`. Positive losses are added in descending score
order. If adding a loss first crosses a non-negative bound, that score is the
threshold. The strict `score > threshold` rule excludes every row tied at that
score.

Practical consequence: with `B = 1`, a meaningful (non-trivial) λ̂ needs roughly `n ≥ B/ε − 1` calibration points (e.g. ε = 0.01 needs ≳ 100; we will use ≥ 1,000 anyway for stable λ̂).

### 2.3 What the guarantee does and does not say

- **Marginal, in expectation**: average regret across traffic that resembles the calibration distribution is ≤ ε. It does **not** bound the regret of any individual prompt, nor of a specific subgroup.
- **Relative to a quality metric**: if `q` is a judge, the guarantee is about judged quality. Judge error is a stated limitation, not hidden.
- **Conditional on exchangeability**: if live traffic drifts away from the calibration distribution, the guarantee can fail. The gateway does not sample audits (§5.6). An opt-in online score monitor can hold auto traffic on strong after a score-distribution alert (§5.7); it cannot see label drift that leaves scores unchanged. Offline studies can recalibrate on a fresh labeled sample. `score_shift` is a DKW score alert and not a risk certificate. Continuous production monitoring and automatic activation remain unvalidated.
- **Bound to a tuple**: `(router version, cheap model id, strong model id, quality metric, ε)`. Changing any element invalidates the artifact. The gateway refuses to load a mismatched artifact.

An optional high-probability variant (Learn-then-Test / Hoeffding–Bentkus style upper confidence bound, `P(R(λ̂) ≤ ε) ≥ 1 − δ`) is a **(stretch)** comparison.

## 3. System overview

```mermaid
flowchart LR
    Client["Client (OpenAI SDK / curl)"] --> GW

    subgraph Gateway["CertiRoute gateway (FastAPI)"]
        GW["Ingress: auth, validation, rate limit"] --> Scope["Scope guard"]
        Scope -->|in scope| Router
        Scope -->|out of scope| Strong
        Router["Router: features + predictor s(x)"] --> Decide{"Score above threshold and collision check passes?"}
        Decide -->|yes| Cheap
        Decide -->|no| Strong
        Cheap["Provider adapter: cheap model"]
        Strong["Provider adapter: strong model"]
        Cache["Semantic cache (stretch)"]
        GW -.-> Cache
    end

    CalStore[("Calibration artifacts")] --> Router
    Cheap --> UpC["Cheap model API"]
    Strong --> UpS["Strong model API"]

    Gateway -->|"async events"| Queue["In-process queue"]
    Queue --> DB[("SQLite / Postgres")]
    Queue --> Audit["Audit worker: run other tier, score, store regret"]
    Audit --> DB
    DB --> Drift["Drift + risk monitor"]
    Drift -->|trigger| Recal["Recalibration job"]
    Recal --> CalStore
    DB --> Dash["Dashboard (Streamlit) + Prometheus metrics"]
```

## 4. Request path

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant G as Gateway
    participant R as Router
    participant K as Calibration store
    participant S as Cheap model
    participant B as Strong model
    participant T as Telemetry

    C->>G: POST /v1/chat/completions (stream=true)
    G->>G: authenticate, validate, scope guard
    G->>R: route(messages, epsilon)
    R->>K: lambda_hat(epsilon), in-memory copy
    R-->>G: tier, score, calibration_id
    alt tier is cheap
        G->>S: forward request
        S-->>G: SSE chunks
    else tier is strong
        G->>B: forward request
        B-->>G: SSE chunks
    end
    G-->>C: SSE chunks plus x-certiroute headers
    G--)T: log event (async, non-blocking)
    opt audit sampled with probability p
        G--)T: enqueue audit job
        Note over T: run the other tier, score both outputs, store regret
    end
```

The optional audit sample in that diagram is not implemented. `audit.sample_rate` has no reader (§5.6).

### Key properties of the request path

- **Pre-generation routing.** The route decision uses the prompt and local features. The provider validates the first upstream SSE chunk on its own, then buffers and validates the collected stream before the gateway sends downstream headers. A cheap tool call that arrives after the first text frame therefore falls back to strong. Post-generation quality cascades remain stretch work.
- **Fail-safe direction.** Any internal failure (router error, missing/stale artifact, scope-guard doubt) routes to the **strong** model. Failure never silently makes the system *cheaper*.
- **Provider fallback.** If the cheap attempt fails before returning a usable response or replay stream, the gateway tries strong once. A failed strong attempt can fall back to cheap only with `x-certiroute-allow-downgrade: true`. That response is tagged `degraded` and excluded from the guarantee. While a score-monitor hold is active (§5.7), in-scope auto requests do not downgrade.
- **Interrupted streams.** If an upstream read ends in a timeout or disconnect and the buffered text stream still validates, the gateway replays it, emits an SSE error event and closes the stream. That response stays on the selected tier.

## 5. Components

### 5.1 Gateway API (MVP)

- Endpoints registered in `src/certiroute/gateway/app.py`: `POST /v1/chat/completions`, `GET /v1/models` (lists `certiroute/auto`, `certiroute/strong`, and `certiroute/cheap`), `GET /healthz`, `GET /readyz` (200 with `ready: true` when a valid artifact is loaded and any configured score monitor is observing; otherwise 503 with `ready: false`), and the admin-key routes `GET /admin/monitor` and `POST /admin/monitor/reset` (§5.7). FastAPI also serves `GET/HEAD` on `/docs`, `/docs/oauth2-redirect` (Swagger OAuth redirect), `/redoc`, and `/openapi.json`.
- Planned, not implemented (no route is registered): `GET /metrics` (Prometheus) and `POST /admin/reload-calibration` (admin key).
- Model aliases: `certiroute/auto` (calibrated routing), `certiroute/strong`, `certiroute/cheap` (bypass; for debugging and baselines).
- Request headers: `x-certiroute-epsilon` (must be one of the calibrated ε values), `x-certiroute-mode: auto|strong|cheap`, `x-certiroute-allow-downgrade`.
- Response headers: `x-certiroute-request-id`, `x-certiroute-tier`, `x-certiroute-score`, `x-certiroute-epsilon`, `x-certiroute-calibration-id`, `x-certiroute-degraded`, `x-certiroute-scope`, `x-certiroute-reason`.
- ε is chosen by the caller **independently of calibration outcomes** (picking ε after seeing results would be a different, unvalidated procedure). The artifact stores `λ̂(ε)` for a grid, for example `{0.01, 0.02, 0.05, 0.10}`.

### 5.2 Scope guard (MVP)

The scope guard checks allowed request fields, `n = 1`, fixed decoding settings
(including `stop` when configured), and the character limit. It accepts one user
text message, optionally preceded by one system text message. Language and
embedding-distance checks remain planned. Auto sends out-of-scope requests to
strong with `scope=out`, including tool requests. The strong adapter still
validates response shape and rejects completions with tool calls.

### 5.3 Provider layer (MVP)

- `Provider.chat` asynchronously returns a validated response dict or a `ProviderStream` with an async byte iterator (`chunks`) and async `close`. Provider errors are normalized to `ProviderError`, including malformed `finish_reason` values and streaming responses whose first chunk lacks a framed text event.
- Both tiers use `OpenAICompatProvider` and share a pooled `httpx.AsyncClient` with default HTTPX protocol settings and redirects disabled.
- Each attempt has configurable connect and read timeouts plus an absolute deadline. The gateway uses one attempt per tier on the fallback path. Same-provider retries, backoff and circuit breakers remain planned.
- The live study meters provider calls with its study configuration and budget journal. Offline replay uses the configured pricing scenarios. The standalone gateway forwards supported usage metadata and leaves cost settlement to the evaluation tools.

### 5.4 Router (MVP)

The extractor counts characters, words, digit fraction, plus signs, multiplication
signs, code markers and lines. The learned logistic predictor estimates
`P(regret = 0)` and is fit on `D_router`, disjoint from calibration data. CRC
calibrates the routing threshold on the frozen score. A length-based legacy
predictor is also available. Embeddings, other predictors and a short cheap-model
generation probe remain design options.

### 5.5 Calibration artifact and loader (MVP)

Run from the repository root with the project environment active. This fixture
run generates an artifact and loads it with its matching config during replay.
Use a fresh output directory for each run.

```bash
python -m eval.offline --out results/my-artifact-example
python -m json.tool results/my-artifact-example/calibration-artifact.json
```

The immutable JSON has `schema_version: 2`, `method: crc`, and
`loss: clipped_regret_v1`. `lambda_by_epsilon` uses canonical string keys such
as `"0.1"`. `zero_regret_features` maps feature-vector hashes to calibrated
prompt hashes. The router identity includes the running extractor and collision
lookup digests. Each model identity uses `<base URL without trailing slash>::<model ID>`.
The artifact includes `B`, `n`, the metric, scope and decoding settings, data
provenance, and `created_at` and `expires_at`. The ID is `cal_` plus a SHA-256
digest of the canonical content excluding `calibration_id` itself.

At startup the loader validates the JSON schema and content digest, then checks
the validity interval, model and router identities, metric, scope and epsilon
grid against the current runtime. `GET /readyz` and auto routing repeat the
runtime checks on the in-memory artifact. A new artifact takes effect after
restart. If validation fails, readiness returns 503 and auto routes strong.

### 5.6 Audit sampler and quality scoring (MVP)

**Not implemented in the gateway.** `audit.sample_rate` defaults to 0.02 and has no reader, so no audit is drawn on in-scope traffic. The audit-rate sweep in `EVALUATION.md` is incomplete, and `README.md` records continuous production monitoring as unvalidated. The notes below are the design, not running behavior.

Ground truth rarely exists in production. We make the compromise explicit:

- With probability `p` (default 1–3%, set by budget), a request is **audited**. The audit is drawn **uniformly over all in-scope requests regardless of the routing decision**. Auditing only cheap-routed traffic would bias the risk estimate, because regret for escalated requests is defined as 0 at that λ but needed for other λ values when recalibrating.
- The audit worker obtains both outputs (reusing the served one, running the other tier) and computes `regret` through a pluggable scorer:
  - `VerifiableScorer`: exact match, numeric match, unit-test execution (math/code/MCQ traffic).
  - `PairwiseJudgeScorer`: a judge model decides whether the cheap output is at least as good as the strong one. Validate the judge against ground-truth benchmarks and report its agreement and bias.
- Audit rows feed (a) the live risk estimate and (b) fresh calibration data.

### 5.7 Telemetry, storage and monitor (MVP → stretch)

**Implemented: opt-in online score monitor.** With a `monitor` config section, the gateway (`src/certiroute/monitor/online.py`) feeds each in-scope auto score into consecutive windows and tests each full window with `score_shift` (`src/certiroute/monitor/drift.py`) against a frozen, content-addressed score reference (`src/certiroute/monitor/reference.py`) bound to the calibration id and router identity. A window alert, an exhausted horizon, or an unusable reference routes in-scope auto traffic strong (`drift_alert`, `monitor_horizon_exhausted`, `monitor_unavailable`) and makes readiness 503. An admin reset starts a new horizon. The per-horizon false-alarm bound assumes IID scores and has been checked on synthetic scores only. State is per process and in memory. The detector is not a risk certificate. Setup and limits: `docs/DEVELOPMENT.md`.

**Not implemented in the gateway.** `safety.fail_open_to` is a config field with no reader. The notes below are the design, not running behavior.

- Structured JSON logs (`structlog`) with a request id. **Prompt text is not stored by default**; only a hash and token counts. Full-text logging is opt-in per environment, and audit rows store text only when enabled.
- Metrics (Prometheus): request count by tier/scope/status, escalation rate, router latency histogram, TTFT and total latency by tier, token and estimated cost counters, audit count, rolling audited regret, drift statistics.
- Storage: SQLite (MVP), Postgres (stretch). Tables: `requests`, `audits`, `calibrations`.
- Drift monitor (periodic job): PSI/KS on the score distribution `s(X)` versus calibration, embedding-space drift (for example MMD or a domain-classifier AUC), and a rolling audited-regret estimate with a confidence interval. A breach flags the artifact as `suspect`, which can trigger recalibration or a fail-safe to a more conservative ε.

### 5.8 Semantic cache (stretch)

A cache hit returns an earlier response, whose quality depends on the tier that produced it. Rules: high similarity threshold, cache key includes `(tier, params)`, cache disabled when measuring the guarantee, and a calibration-aware variant treated as part of the policy. The cache is a stretch precisely because it complicates the guarantee story.

### 5.9 Dashboard (MVP-lite)

Streamlit app reading the DB: cost saved vs always-strong, escalation rate over time, audited regret with CI against ε, drift indicators, calibration history, and a "playground" showing score and route for a typed prompt. Grafana on Prometheus is a stretch.

## 6. Offline pipeline

```mermaid
flowchart TD
    D["Prompt pool: benchmarks + sampled traffic"] --> Dedup["Dedup + split guard"]
    Dedup --> Collect["Collect paired outputs: cheap and strong, temp 0, resumable"]
    Collect --> Score["Score quality q for both outputs"]
    Score --> Split{"Split by hash"}
    Split --> DR["D_router: train predictor"]
    Split --> DC["D_cal: calibration pool"]
    Split --> DT["D_test: held out for evaluation"]
    DR --> Fit["Fit router, save version"]
    Fit --> Calib["Compute scores s on D_cal, run CRC per epsilon"]
    DC --> Calib
    Calib --> Art["Write calibration artifact"]
    Art --> Valid["Guarantee suite: repeated random splits, shift tests"]
    DT --> Valid
    Valid --> Report["Figures + results JSON"]
    Art --> Gateway["Deploy to gateway"]
```

Collection is the expensive step (both models on every prompt). It is async, cached on a hash of `(prompt, model, params)`, and resumable so API failures never cost completed work.

## 7. Recalibration and drift (MVP → stretch)

1. **Scheduled/triggered recalibration (MVP):** pool recent audit rows with the original calibration data (optionally recency-weighted), refit λ̂ with CRC, publish a new artifact, hot-reload.
2. **Weighted CRC under covariate shift (stretch):** estimate a density ratio `w(x)` with a domain classifier (calibration vs recent traffic) and use weighted CRC. Depends on the theory analysis in `SPLIT.md` (T4).
3. **Online threshold update (stretch):** `λ_{t+1} = clip(λ_t + η·(L_t − ε))`, an adaptive-conformal-style update that targets long-run average risk ε without exchangeability. Needs a bound derived and verified by the theory partner (T5) and audit labels.

## 8. Key design decisions

| # | Decision | Rationale | Trade-off |
|---|---|---|---|
| D1 | Pre-generation routing | Preserves streaming; keeps router latency to a few ms | Cannot use the cheap model's actual answer as a signal |
| D2 | Regret-vs-strong loss, clipped at 0 | Bounded, monotone in λ, interpretable ("quality points lost vs strong") | Conservative: cheap model being better than strong earns no credit |
| D3 | Strict `>` rule for cheap | Right-continuity needed for CRC assumptions | Subtle; covered by unit tests |
| D4 | Router trained on data disjoint from calibration | Required for exchangeability of calibration scores | Less data for each |
| D5 | One global λ per ε (no per-domain thresholds) in MVP | Marginal guarantee is simple and sound | Groups with different difficulty can be treated unequally; group-conditional is a stretch |
| D6 | Audits sampled uniformly over all in-scope traffic | Unbiased risk estimate and reusable calibration data | Costs extra calls (bounded by `p`) |
| D7 | Fail toward the strong model | Failures degrade cost, not quality | Outages raise spend |
| D8 | Artifact bound to a model/router/metric tuple | Prevents silently applying a stale guarantee | Any model upgrade needs recalibration |
| D9 | Temperature 0 for calibration/eval | Reduces noise in `q`; makes experiments reproducible | Live traffic may use other temperatures: scope guard covers calibrated params |
| D10 | Judge-based scoring is an explicit, validated plug-in | Honest about the production-label problem | Guarantee is about judged quality |
| D11 | Prompt text not logged by default | Privacy-by-default | Debugging needs opt-in logging |

## 9. Tech stack

| Layer | Choice | Why | Alternatives |
|---|---|---|---|
| Language | Python 3.12 | Whole stack (serving + stats) in one language | — |
| API | FastAPI + Uvicorn (uvloop) | Async, typed, easy OpenAPI | Starlette, Litestar |
| Validation | Pydantic v2 | OpenAI schema models, settings | — |
| Upstream HTTP | `httpx.AsyncClient` | Streaming, pooling, timeouts | `aiohttp` |
| Streaming | SSE passthrough via `StreamingResponse` | Keeps OpenAI wire format | `sse-starlette` |
| Embeddings | `sentence-transformers` small model (CPU) | Cheap, easy | ONNX Runtime export (stretch) |
| Predictor | scikit-learn / LightGBM | Fast, small, debuggable | PyTorch MLP |
| Stats | NumPy, SciPy, pandas | CRC, bootstrap, plots | — |
| Storage | SQLite → Postgres via SQLAlchemy | Zero-ops MVP | DuckDB for analysis |
| Vector search | FAISS (stretch: cache, kNN OOD) | Simple, local | hnswlib |
| Metrics/logs | `prometheus-client`, `structlog`, OpenTelemetry (stretch) | Standard | — |
| Dashboard | Streamlit | Fastest to build | Grafana |
| Load testing | Locust (k6 optional) | Python-native | k6 |
| Testing | pytest, hypothesis, respx (mock httpx) | Property tests for CRC | — |
| Tooling | uv, ruff, mypy, pre-commit | Fast, modern | poetry |
| Packaging/CI | Docker, docker-compose, GitHub Actions | Reproducible demo | — |

## 10. Testing strategy (architecture-relevant)

- **Unit:** CRC function (known small cases), loss monotonicity, tie handling, empty-set fallback, artifact loader checks.
- **Property-based (`hypothesis`):** for random scores/regrets, `R̂_n(λ)` is non-increasing; `crc_lambda` is non-decreasing as ε decreases; λ̂ = 1 when `n < B/ε − 1`.
- **Simulation:** synthetic data with known `R(λ)`; repeat many calibration draws; check the mean test risk ≤ ε.
- **Contract:** a recorded OpenAI-SDK conversation (streaming and not) passes unchanged through a mock upstream; chunk order and `[DONE]` preserved.
- **Failure injection:** upstream timeouts, 429, mid-stream disconnects, corrupt artifact, DB down.
- **Evaluation:** see `EVALUATION.md`.

## 11. Repository layout

```
certiroute/
├── src/certiroute/
│   ├── gateway/        # app.py, routes, schemas (OpenAI types), streaming, headers
│   ├── providers/      # base.py, openai_compat.py, pricing.py
│   ├── router/         # features.py, predictor.py, policy.py, scope.py
│   ├── calibration/    # losses.py, crc.py, ltt.py, shift.py, artifact.py
│   ├── scoring/        # verifiable.py, judge.py
│   ├── monitor/        # drift.py, audit.py, recalibrate.py
│   ├── cache/          # (stretch)
│   └── telemetry/      # logging.py, metrics.py, db.py
├── eval/               # collect.py, fit_router.py, calibrate.py, guarantee_suite.py, shift.py, baselines.py, plots.py
├── dashboard/          # streamlit app
├── configs/            # models.yaml, pricing.yaml, gateway.yaml, eval.yaml
├── artifacts/          # calibration JSONs (small), router weights (git-lfs or release assets)
├── tests/              # unit, property, contract, failure
├── docs/               # theory notes, ADRs, report
├── AGENTS.md           # instructions for coding agents
├── Makefile            # make test | lint | collect | calibrate | reproduce | serve
├── docker-compose.yml
└── pyproject.toml
```

## 12. Security, config and privacy

- Upstream API keys only via environment variables / secrets; never in artifacts or logs.
- Gateway auth: one static bearer key from `CERTIROUTE_API_KEY` (MVP). No usable default key is built in. If that variable is unset, `GET /v1/models` and `POST /v1/chat/completions` reject every bearer. The published string `certiroute-local` is rejected as `CERTIROUTE_API_KEY`. `CERTIROUTE_ALLOW_INSECURE_LOCAL_KEY=1` is an explicit local opt-in that accepts the published development key and logs a warning. The admin monitor routes use a separate bearer, `CERTIROUTE_ADMIN_API_KEY`. If it is unset or blank they reject every bearer with 401. Startup rejects an admin key equal to `CERTIROUTE_API_KEY` or to `certiroute-local`, and the admin bearer is not accepted on `/v1/*` routes.
- Rate limiting: in-memory token bucket per key (MVP); Redis-backed (stretch).
- Prompt text redaction by default in logs and DB; opt-in flag for development.
- Datasets keep their original licences; WildChat/LMSYS-style real-user data may be gated; check terms before use.

## 13. Performance targets (to be measured, not promised)

- Router overhead (feature extraction + predictor) measured separately from upstream latency; target a small fraction of typical TTFT.
- Gateway adds no more than a few ms at p95 against a mock upstream at moderate concurrency.
- Streaming chunks forwarded without buffering.

## 14. Open questions (owners in `SPLIT.md`)

1. Best loss definition for open-ended tasks (binary regret vs soft judge score).
2. How much judge noise breaks the guarantee in practice, and can it be bounded?
3. Best way to handle ε-grid selection without losing validity.
4. Is a single λ acceptable across very heterogeneous traffic, or do we need group-conditional (Mondrian) calibration?
5. Choice of drift statistic with the best power/false-alarm trade-off on realistic shifts.
