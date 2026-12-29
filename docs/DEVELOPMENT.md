# Running the minimal gateway

Run from the repository root with Python 3.12 or newer. Python 3.12 remains the
architecture's reference version. The current implementation forwards real
OpenAI-compatible responses and supports a learned local-feature router with CRC
thresholds. It is not the completed evaluation or production gateway.

For the fully local path, start with [OFFLINE_EVALUATION.md](OFFLINE_EVALUATION.md).
It needs neither provider configuration nor API keys and includes the learned
router, calibration and a held-out quality/cost comparison. The provider setup
below applies when you later switch to real model outputs.

## Install and configure

With uv:

```powershell
uv sync --extra dev
Copy-Item .env.example .env
```

Or on Windows with Python/venv:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Skip the copy if you already have a configured .env. On POSIX use
`python3.12 -m venv .venv`, `.venv/bin/python` and `cp .env.example .env`.

Edit `configs/gateway.yaml`:

- Set `models.cheap.base_url` and `models.strong.base_url` to the provider API
  roots ending in `/v1` (not `/chat/completions`).
- Set the exact cheap and strong model IDs. Both tiers may use the same provider
  endpoint or different OpenAI-compatible providers/local servers.
- With the bundled config, set `CHEAP_API_KEY` (Groq) and `XAI_API_KEY` (xAI) in
  `.env`. For custom providers, use the exact `api_key_env` name for each tier.
  Process environment wins over `.env`. Blank keys omit Authorization, which is
  useful for local servers.
- Set `CERTIROUTE_API_KEY` to a secret you choose. The gateway ships no usable
  default bearer. If that variable is unset or blank, `GET /v1/models` and
  `POST /v1/chat/completions` reject every credential, including the old
  published value `certiroute-local`. Setting `CERTIROUTE_API_KEY` to that
  published string is rejected. Gateway credentials are never forwarded
  upstream.
- A trusted local process may instead set `CERTIROUTE_ALLOW_INSECURE_LOCAL_KEY=1`
  and leave `CERTIROUTE_API_KEY` unset. The environment value must be exactly
  `1`. The gateway then accepts bearer `certiroute-local` and logs a warning.
  Do not enable that flag on a shared or exposed host.
- `CERTIROUTE_ADMIN_API_KEY` is the bearer for the admin monitor routes only.
  If it is unset or blank, those routes reject every bearer with 401
  `admin_key_not_configured`. Startup rejects an admin key equal to
  `CERTIROUTE_API_KEY` or to the published `certiroute-local`. The admin bearer
  is not accepted on `/v1/*` routes.
- Choose models supporting the configured chat generation parameters:
  temperature 0, max_tokens 256 and top_p 1 by default. No model IDs/prices are
  assumed or recommended by the implementation.
- YAML 1.1 reads `yes`, `on` and `true` as booleans. A boolean in
  `calibration.allowed_epsilons`, `calibration.default_epsilon`, `scope.max_tokens`
  or `scope.max_chars` fails config loading instead of becoming 1.

Start:

```powershell
.\.venv\Scripts\python -m uvicorn certiroute.gateway.app:app --host 127.0.0.1 --port 8080
```

The uv equivalent is `uv run uvicorn certiroute.gateway.app:app --port 8080`.
Open `http://127.0.0.1:8080/docs` for the API schema.

## First real request: strong passthrough

No artifact is needed for forwarding. With no valid artifact, auto routes to
strong and readiness is 503. Health is 200. In a second PowerShell terminal:

```powershell
$body = @{
    model = "certiroute/auto"
    messages = @(@{role = "user"; content = "What is 17 * 23?"})
} | ConvertTo-Json -Depth 5
# Use the CERTIROUTE_API_KEY value from .env. Bearer certiroute-local is
# accepted only when CERTIROUTE_ALLOW_INSECURE_LOCAL_KEY=1 and no API key is set.
Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType application/json -Headers @{Authorization = "Bearer <CERTIROUTE_API_KEY>"} -Body $body
```

This contacts the configured upstream and can incur provider costs. The gateway
replaces the alias with the selected tier's model ID and returns a validated text
completion, including any model ID and usage provided by the upstream. Both tiers
reject tool-call responses and malformed `finish_reason` values. A finish
reason may be a string, null or absent. Provider errors are sanitized.
Completion JSON is parsed strictly: duplicate keys (also keys differing only in
case, spacing or punctuation), `NaN`/`Infinity` and unpaired surrogates fail.
Tool-call keys, tool/function/error finish reasons and error objects are matched
in any spelling (`Tool_Calls`, `functionCall`, `Error`).

With `stream: true`, the first upstream SSE chunk must contain a text event
closed by a blank line. A stream that reaches clean EOF after a single chunk
can also end with a line-terminated text event. Bare JSON with an SSE content
type, an initial event split across chunks and a standalone initial
`: keep-alive` chunk fail validation. Field names are exact, so ` data` is
ignored and bare `data` adds an empty value to the current event. Other fields
are still screened: an `event` field naming an error in any case fails its event
even if a later `event` field renames it, and a tool-call name in a comment, `id`,
`retry` or unknown field fails the stream. A keep-alive
comment alongside a complete text event in the first chunk is accepted. Later
events can span chunks. The adapter collects and validates the rest of the
upstream stream before sending downstream headers and replaying the bytes.
An invalid cheap stream can fall back before any response is sent. If a timeout
or disconnect leaves a valid buffered text stream, the gateway replays the prefix,
emits an SSE error event and closes on that tier.

## Build a calibration artifact

1. Freeze model revisions/endpoints, metric, feature version, hyperparameters,
   scope and epsilon grid before examining calibration outcomes. The learned
   score is a logistic estimate of zero regret using prompt-side features only.
   Scaling statistics and weights are trained exclusively on `D_router`.
2. Collect both models' outputs at the exact configured settings, score each
   using the versioned quality metric in [EVALUATION.md](../EVALUATION.md), and
   isolate the calibration split. Preserve raw outputs, usage and collection
   metadata separately. Do not calibrate on final test data or tune the score on
   calibration outcomes. Exact and lexical near duplicates are rejected by the
   training/calibration scripts; semantic leakage checks remain a responsibility
   of the collection and splitting pipeline.
3. Save a frozen paired-output JSON using the format below. Model identities are
   `<base_url_without_trailing_slash>::<model_id>`. The loader requires the dataset
   model identities, metric and scope to match the config.
4. Fit the router on the separate training JSON, then calibrate on the calibration
   JSON. Both commands run offline and refuse to overwrite existing artifacts:

```powershell
.\.venv\Scripts\python -m eval.fit_router --config configs/gateway.yaml --input data/router-train.json --out artifacts/router.json
.\.venv\Scripts\python -m eval.calibrate --config configs/gateway.yaml --input data/calibration-pairs.json --out artifacts/calibration.json
```

The following is a **schema illustration**, not real calibration data:

```json
{
  "models": {
    "cheap": "http://127.0.0.1:8001/v1::replace-with-cheap-model-id",
    "strong": "http://127.0.0.1:8002/v1::replace-with-strong-model-id"
  },
  "quality_metric": {"name": "exact_match", "version": "1"},
  "scope": {"max_chars": 16000, "temperature": 0, "max_tokens": 256, "top_p": 1},
  "sources": ["replace-with-collected-source"],
  "collected_at": "2026-10-23T00:00:00Z",
  "rows": [
    {
      "request": {
        "messages": [{"role": "user", "content": "What is 17 * 23?"}],
        "temperature": 0,
        "max_tokens": 256,
        "top_p": 1
      },
      "q_strong": 1.0,
      "q_cheap": 0.0
    }
  ]
}
```

Use actual paired scores in [0,1]. The CLI trusts their correctness and provenance;
hashing detects content changes, not truthful labels. One row will yield
always-strong at the default grid. The finite-sample correction needs roughly
`n >= 1/epsilon - 1` even for a nontrivial candidate; aim for at least 1,000
representative calibration prompts as planned in EVALUATION.md.

Artifacts contain the corrected thresholds, sample count, dataset hash, scorer
identity/hash, provider/model identities, metric, scope/decoding settings, creation
and expiry times. Their id hashes canonical content excluding the id itself.
The CLI refuses to overwrite an existing file; use a new artifact filename for
each recalibration, update the config path and restart the gateway. Default
validity is seven days (`--valid-days` changes it); this is an operational expiry
policy, not a guarantee that traffic stays exchangeable for that duration.

## Calibrated routing and API behavior

After creating an artifact, restart the gateway. Readiness becomes 200 when its
schema, hash, identities, scope, epsilon grid and expiry validate. It does not
probe provider availability or certify the dataset's representativeness.
Expiry is checked at startup, on readiness probes and during auto routing.

In-scope auto requests with a valid artifact route cheap only when `score > threshold`
and the collision check passes. Ties route strong. A prompt absent from the
calibration entries for a feature vector observed only at zero regret routes
strong with `feature_collision` even when it clears the threshold. Missing,
malformed, expired or mismatched artifacts give readiness 503 and send auto
requests to strong. Epsilon must match a configured grid point.

The calibrated scope accepts one user text message, optionally preceded by one
system text message, at the configured generation settings and length limit.
Omitted temperature/max_tokens/top_p are filled with configured values for both
tiers. Other generation parameters, multi-turn messages, tools, multimodal
content, n > 1 and excess length go strong. The gateway forwards unknown options
to strong, where the same text-response validation applies, including rejection
of tool-call completions. Exchangeability remains an assumption. Language and
embedding-based distribution shift checks are outside this guard's scope.

| API/header | Behavior |
|---|---|
| GET /healthz | Process liveness |
| GET /readyz | 200 with a valid artifact and, if a monitor is configured, an observing monitor; otherwise 503 |
| GET /v1/models | Authenticated list of auto/strong/cheap aliases |
| POST /v1/chat/completions | Authenticated JSON or SSE forwarding |
| GET /admin/monitor | Admin bearer; score-monitor state, or 404 without a monitor |
| POST /admin/monitor/reset | Admin bearer; starts a new monitoring horizon, 409 if the monitor is unavailable |
| x-certiroute-epsilon | Must be on the configured/calibrated grid; default from config |
| x-certiroute-mode | auto/strong/cheap; may override auto alias; conflicts with explicit tier aliases return 400 |
| x-certiroute-allow-downgrade | Only literal true enables strong-to-cheap failure fallback; ignored while a score-monitor hold is active |

Explicit strong/cheap aliases bypass calibration; explicit cheap is tagged
degraded and excluded from the claim. Cheap-provider failure before output falls
back once to strong. Strong-provider failure does not silently downgrade; an
opted-in downgrade is tagged degraded with no calibration id. A failed fallback
returns an error without cycling between providers.

Routing headers report request id, final tier, score (or unavailable), epsilon,
calibration id (or none), degraded flag, scope and reason. A validated artifact
supports marginal expected regret only under the assumptions in ARCHITECTURE.md.
Neither readiness nor a happy-path test establishes real-traffic validity.

## Online score-shift monitor (opt-in)

The monitor compares live router scores with a frozen reference sample of scores and
holds auto routing on strong after an alert. It is off unless the config declares it:

```yaml
monitor:
  reference: artifacts/score-reference.json
  window_size: 100      # in-scope auto requests per window (required)
  horizon_windows: 10   # windows per declared horizon (required)
  alpha: 0.05           # false-alarm budget per horizon (default 0.05)
```

Build the reference from unlabeled in-scope prompts drawn from the distribution the
calibration artifact represents. No provider is called:

```powershell
.\.venv\Scripts\python -m eval.monitor_reference --config configs/gateway.yaml --input data/reference-prompts.json --out artifacts/score-reference.json
```

The input is a JSON object with `sources`, `collected_at` and a list of OpenAI-style
`requests`. Each request must be in scope and must not overlap the router training
data. The requests must be pairwise distinct under the calibration exact and
near-duplicate rules. The output stores scores, the input file's SHA-256, sources and
dates, but no prompt text. Its id is a content hash. It is bound to the current
calibration id and router identity, and the CLI refuses to overwrite an existing
file. When the config declares a monitor, the CLI prints the alert threshold for its
window and horizon, or warns that the reference is too small for any window to alert.

At startup the gateway loads and validates the reference. If it is missing, tampered,
future-dated, bound to another calibration or router, or too small for any window to
alert, in-scope auto requests route strong with reason `monitor_unavailable`. Readiness
then returns 503. While the monitor runs:

- The score of each in-scope auto request joins the current window before forwarding.
  Explicit `cheap`/`strong` requests and out-of-scope requests are not observed.
- A full window is tested with `score_shift` against the reference (see
  [DRIFT.md](DRIFT.md)). On an alert, the request that completed the window and every
  later in-scope auto request route strong with reason `drift_alert`. The alert
  latches until an admin reset or a restart.
- If all `horizon_windows` windows pass, the horizon's false-alarm budget is spent.
  In-scope auto requests then route strong with reason `monitor_horizon_exhausted`
  until a reset or restart starts a new horizon.
- Readiness is 503 in every blocking state. Its `monitor` field names the reason.
- A hold also disables `x-certiroute-allow-downgrade` for in-scope auto requests: if
  strong fails, the client gets the strong error rather than a cheap answer.

`POST /admin/monitor/reset` starts a new horizon with a fresh `alpha` against the same
reference. After a `drift_alert`, follow the recalibration procedure in
[DRIFT.md](DRIFT.md) rather than resetting on the old artifact. Monitor state is per
process and in memory. Separate workers each keep their own state and horizon, so the
bound below applies to each worker's traffic separately. A restart starts a new
horizon. Alert logs name the reason, window count, horizon and calibration id; reset
logs name the previous state and the new horizon. Neither includes prompt text.

Under IID score traffic with no score shift, the probability of any alert within one
horizon is at most `alpha` (two DKW bands and a union bound). The tests check this
only on synthetic IID scores. Autocorrelated traffic does not inherit the bound, and a
score-only test cannot see label drift that leaves the score distribution unchanged.
The monitor has not been run on production traffic.

## Checks and current limits

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m ruff format --check .
.\.venv\Scripts\python -m mypy
```

Tests use synthetic calibration fixtures and mocked HTTPX upstreams, including
both tiers, SSE ordering, strict ties, invalid/expired artifacts, fallback, the
score monitor and the calibration and reference CLIs. They incur no provider costs. The README links to the frozen
results and commands for real-output benchmark, sensitivity and shift replays,
drift evaluation, plotting and live-snapshot verification.

The minimal adapter pools connections and bounds connect/read/total timeouts
(defaults 5/60/120 seconds per provider attempt; configurable under each model).
Automatic same-tier retries/backoff, circuit breakers, rate limits, metrics,
live pricing, labeled audit jobs, embedding features, language/OOD detection,
calibration hot reload, Docker/Compose and the full evaluation suite remain future
increments.
