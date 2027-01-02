# Changelog

## Round 54

- Budget journal replay rejects a line that repeats a key. `json.loads` kept the
  last value: a settle with `"usd": 0.40, "usd": 0.10` charged $0.10, a reserve
  with `"usd": 0.50, "usd": 0.10` halted the budget on an honest $0.40 settle,
  and a repeated `id` moved a charge to another reservation. Opening such a
  journal now raises `ValueError` and leaves the file unchanged. A complete line
  is never quarantined as a torn append. Other skip rules (invalid amounts,
  settlements without a reserve) are unchanged.
- Resume (`load_checkpoint`) rejects repeated keys in `responses.jsonl`,
  `splits.json` and `results.json`. A saved `"phase": "test", "phase":
  "acquisition"` row was reused as acquisition, and `"ok": false, "ok": true`
  became a reusable success. Saved `ok` and `cost_known` must be JSON booleans
  (`"false"`, `1` and `"true"` were truthy successes), and a reused success
  needs the integer status 200 (`200.0` passed).
- The full study reads `--pilot-report` without repeated keys, so
  `"eligible_for_full_study": false, "eligible_for_full_study": true` no longer
  starts the paid run. A malformed or non-object pilot report exits 2 with
  `Invalid pilot report` instead of a traceback.

## Round 53

- The gateway parses the chat request body with `strict_json`. A repeated key
  kept its last value: `"model": "certiroute/auto", "model": "certiroute/cheap"`
  took the explicit cheap bypass, a second `"stream"` switched the upstream
  request to SSE, and a second `content` in a message routed on the last text
  while a first-key reader saw the first. These bodies now get 422
  `json_invalid` ("Duplicate object key").
- `NaN`, `Infinity`, an overflowing exponent such as `1e999`, and a lone
  surrogate (`"\uD800"`, or its raw UTF-8 bytes) anywhere in the body used to
  parse and then fail upstream encoding with HTTP 500. The escapes now get 422
  `json_invalid`, and raw surrogate bytes get the same 400 as any other invalid
  UTF-8 body. UTF-8 with a byte order mark, UTF-16 and UTF-32 bodies still
  parse, as they did with `json.loads`.
- `stream` must be a JSON boolean. `"yes"`, `"on"`, `1` and `1.0` were read as
  true and forwarded as `stream: true`; `"false"` and `0` as false. They now get
  422 `bool_type`.
- Body parsing runs before the handler's bearer check, so an unauthenticated
  body with a repeated key now gets 422, as truncated JSON already did. Valid
  bodies without a valid bearer still get 401.

## Round 52

- The gateway's learned router weights, calibration artifact and monitor score
  reference are parsed with `strict_json`, so a repeated key fails instead of
  keeping its last value. A file with `"0.02": 0.5, "0.02": 0.0` under the id
  of the second value served lambda 0.0 (every in-scope auto request cheap) while
  a first-key reader saw 0.5. A repeated `intercept` or `scores` did the same.
- Their numbers must be JSON numbers, and counts and schema versions JSON
  integers. A `false` threshold loaded as lambda 0.0 once the id was recomputed.
  `true` weights, means, scales and reference scores loaded as 1.0. A quoted
  threshold, weight or score, `B: true`, `n: 120.0`, `schema_version: 2.0`,
  `iterations: 1500.0` and `seed: true` loaded under the unchanged id, because
  each hash covers the coerced values. A rejected file fails closed as before:
  `calibration_unavailable` or `monitor_unavailable`, with `/readyz` at 503.
- `eval.calibrate`, `eval.fit_router` and `eval.monitor_reference` parse their
  inputs with `strict_json`. A row with `"q_cheap": 0.0, "q_cheap": 1.0` was
  calibrated as a cheap success, and a second `requests` array replaced the
  first. Qualities must be JSON numbers: `true` and `"0.0"` exit 2. Truncated
  input now reports `JSONDecodeError` instead of `ValidationError`.

## Round 51

- The dashboard rejects malformed provenance and grid fields with 503 instead
  of serving them. `study.repeats: true` showed 5 draws, `"1000"` showed
  `"10001000100010001000"` and `-1` showed -5. Any object with a length (a
  string, a short list) became the example count. A boolean `pricing.as_of` or
  shift `calibration_size` / `test_size` / `repeats` was served as JSON `true`.
  `non_rejections` and `cell_count` accepted `true`, `"3"`, `1.5` and negatives.
  A repeated epsilon or calibration size passed the completeness check and was
  listed twice in the selector.
- Counts and sizes must be JSON integers: repeats, sizes and `cell_count` at
  least 1, `non_rejections` at least 0 and at most `cell_count`. Selected source
  indices must be unique non-negative integers. The pricing date must be a real
  `YYYY-MM-DD` date. Epsilons must be unique numbers in (0, 1], and calibration
  sizes unique positive integers. Shift study sizes are checked when present.

## Round 50

- The live-study JSON spec rejects booleans and duplicate keys. `"budget_usd":
  true` planned a $1.00 ceiling, `"epsilon": true` built the gateway at
  epsilon 1, `"max_tokens": true` bounded output at 1 token, and a JSON `true`
  token price read as $1/M. A repeated `"epsilon"` kept the last value. Budgets,
  epsilon, pacing and prices must be finite JSON numbers. `max_tokens` and the
  split sizes must be JSON integers. The spec loads with `strict_json`, which
  also rejects NaN, a UTF-8 BOM and non-object documents. Malformed JSON now
  exits 2 with the parser error instead of a traceback.
- `build_artifact` refuses paired outputs whose `collected_at` is after the
  artifact's `created_at`. Before, a future collection time was hashed into the
  artifact. An unrepresentable `--valid-days` (for example `999999999`) now
  raises `ValueError`, so `eval.calibrate` exits 2 with its usual short message
  instead of an `OverflowError` traceback.
- `eval.fit_router` exits 2 with `Router fit failed (<error type>)` on a missing
  or malformed config or input, or an unwritable output, the same way
  `eval.calibrate` does. It used to print a traceback, and Pydantic tracebacks can
  contain prompt text.

## Round 49

- The dashboard rejects malformed result metrics with 503 instead of serving
  them. A non-string model identity raised `AttributeError` (HTTP 500). JSON
  `true` quality, regret, cost, savings or exceedance fraction read as 1.0
  (`true` cheap quality showed as perfect), and quoted numbers were parsed;
  metrics must now be JSON numbers. Cost must be non-negative and savings at
  most 1, since savings is 1 minus routed cost over strong cost. Negative
  savings stay legal: routing can cost more than strong-only when the cheap
  tier is priced higher.
- A passed-through upstream 429 keeps one plain delta-seconds `Retry-After`
  (normalized, for example ` 007 ` becomes `7`) so clients can back off. HTTP
  dates, fractions, signs, non-ASCII digits, values over 10 digits and repeated
  headers are dropped. Other upstream headers and bodies stay sanitized, and
  non-429 errors never carry the header.
- The live-study meter accepts the in-scope `max_tokens: 256.0` the gateway
  forwards; it refused every such request. It also rejects JSON `true`, which
  was reserved as a bound of 1 token.

## Round 48

- Study YAML for `eval.sensitivity`, `eval.shift` and `eval.repeated` loads with
  the strict loader used for gateway config. YAML 1.1 read `calibration_size: 010`
  as 8, and pydantic turned `test_size: yes` into 1 and `fixed_threshold: yes`
  into 1.0, so a sweep declared at 264 test rows could run at 1 and the
  documented 0.5 fixed threshold could become always-strong. Study integers and
  numbers now reject booleans, quoted strings and non-decimal integers, integer
  fields reject floats such as `264.0`, and a repeated key fails. The shipped
  study files load unchanged.
- The dashboard requires the sensitivity study's `test_size` to be a positive
  JSON integer. `true` divided every cost by one and served HTTP 200 with costs
  264 times too high; it now returns 503 like other malformed results.

## Round 47

- Gateway config YAML and fixture pricing YAML load with a strict safe loader.
  Integers must be plain decimal: YAML 1.1 read `010` as octal 8, `0x10` as 16,
  `0b10` as 2, `1_0` as 10 and `1:30` as 90, which moved `scope.max_chars`,
  `scope.max_tokens`, `router.length_scale`, `monitor.window_size` and pricing
  rates without an error. Floats may not use underscores or base 60 colons. A
  repeated mapping key fails instead of replacing the earlier value, so a second
  `default_epsilon` or `input_per_million` no longer wins. These errors are
  `StrictYAMLError`, a `ValueError`. Every shipped YAML file loads unchanged.
- `calibration.allowed_epsilons`, `calibration.default_epsilon`,
  `router.length_scale`, `scope.max_chars` and `scope.max_tokens` are strict.
  A quoted `"0.02"` no longer loads as an epsilon, and `max_tokens: 256.0` no
  longer loads as 256. Ints still load as floats.
- `Budget` holds a thread lock across the cap check and the journal append in
  `reserve`, and across `settle`, appends and totals. Twenty threads reserving
  $0.20 against the $2.50 cap charged $4.00 before; now 12 succeed ($2.40).

## Round 46

- The live budget journal no longer quarantines a complete record. Only an
  unfinished final append counts as torn: a last line with no line ending that
  starts with `{` and holds printable ASCII, or NUL padding. Any other unreadable
  line fails closed and leaves the journal untouched. Before this, a complete line
  that failed to parse with nothing valid after it (a raw form feed, UTF-16 bytes,
  invalid UTF-8) was quarantined and the journal truncated. The budget could then
  replay at $0.00 and spend the cap again.
- A UTF-8 BOM at the start of a journal line is ignored, so a BOM-prefixed
  reservation keeps its hold instead of being quarantined.
- YAML booleans (`yes`, `on`, `true`) no longer load as 1.0 in
  `calibration.allowed_epsilons` or `calibration.default_epsilon`, which made
  epsilon 1 and lambda 0 the vacuous operating point. Nor do they load as 1 in
  `scope.max_tokens` or `scope.max_chars`. Config loading fails instead.
- `restore_exact_fields` rejects an `*_exact` sidecar that does not round to its
  saved float, so a sidecar can no longer replace a dashboard CRC or baseline
  metric. The dashboard checks shift-row sidecars too, and parses both study files
  strictly: duplicate keys, `NaN` and `Infinity` give the documented 503.

## Round 45

- Completion JSON from either tier is parsed strictly before validation. Duplicate
  object keys are rejected, including keys that differ only in case, spacing or
  punctuation (`choices` and `Choices`), so a first-key-wins or case-insensitive
  client cannot read a field the validator never saw in the forwarded bytes.
  `NaN`, `Infinity`, overflowing numbers and unpaired UTF-16 surrogates are
  rejected too, so those bodies fall back or return 502 instead of HTTP 500.
- Tool-call and error detection ignores case, spacing and punctuation:
  `Tool_Calls`, `tool-calls`, `functionCall` and `tool_use` keys, tool,
  function and error finish reasons, and `Error`, `ERROR` and `errors` objects
  all fail validation.
- An SSE event fails if any of its `event` fields names an error, in any case
  and whether or not a later `event` field renames it. A tool-call name in an
  SSE comment, `id`, `retry` or unknown field fails the stream.
- While a score-monitor hold is active (`drift_alert`,
  `monitor_horizon_exhausted`, `monitor_unavailable`),
  `x-certiroute-allow-downgrade: true` no longer turns a strong failure on an
  in-scope auto request into a cheap answer. Explicit tiers are unchanged.

## Online score-shift monitor (opt-in)

- A `monitor` config section makes the gateway test consecutive windows of
  in-scope auto router scores against a frozen score reference with the
  finite-horizon DKW `score_shift` test. An alert, an exhausted horizon or an
  unusable reference routes in-scope auto traffic strong (`drift_alert`,
  `monitor_horizon_exhausted`, `monitor_unavailable`) and makes `/readyz`
  return 503. Explicit tiers and out-of-scope requests are not observed.
- `python -m eval.monitor_reference` builds an immutable, content-addressed
  score reference bound to the calibration id and router identity. It stores
  scores and input provenance, never prompt text, and makes no provider calls.
- `GET /admin/monitor` and `POST /admin/monitor/reset` require
  `CERTIROUTE_ADMIN_API_KEY`. Without it both routes return 401. The admin key
  must differ from `CERTIROUTE_API_KEY` and from `certiroute-local`, and it is
  not accepted on `/v1/*` routes.
- `shift_threshold` and `can_alert` expose the detector threshold. A monitor
  whose threshold is at least 1 could never alert and is rejected.
- Configs without a monitor section serialize as before.
- The exact-value helpers live in `certiroute.exact_values`, so the packaged
  dashboard does not import the unpackaged `eval/` directory.
  `eval.exact_values` re-exports the same objects.

## Round 44

- Compare the empirical-CDF distance and DKW threshold before rounding them
  to floats for reporting.
- Accept a later SSE event split across chunks when the first text event is
  already framed. Validate the assembled stream before forwarding it.
- Compare the exact journal amounts during replay so a settlement above its
  hold halts reservations even when both amounts round to the same float.
- Report failed catalog checks as soon as the HTTP status is available, so a
  body reset cannot hide the provider and status.
- Retry complete HTTP 429 refusals after a read reset during full acquisition,
  including refusals with priceable usage. Charge each attempt at that usage.

## Round 43

- Calculate the DKW threshold in log space so very small positive `alpha`
  values produce a finite bound.
- Preserve spaces in SSE field names and require the initial text event to be
  framed within the first chunk when more chunks follow. A bare `data` field
  adds an empty value to its event.
- Journal replay skips negative amounts even when they underflow to zero.
  A later settlement above its original hold raises the charge and halts
  new reservations.
- Full acquisition retries a complete HTTP 429 refusal followed by a read
  reset on the usual 429 schedule. Catalog failures identify the provider,
  status and failed catalog request.

## Round 42

- The published local bearer requires the literal environment value `1` and an
  unset API key.
- CRC compares positive corrected regret exactly at the supplied epsilon,
  preserving equality and the existing zero-regret float floor.
- Non-string, non-null `finish_reason` values fail completion validation.
  Streaming responses require a framed text event in the first chunk. Invalid
  cheap responses trigger the regular strong fallback.
- Metering recovers complete JSON usage before an invalid UTF-8 tail, including
  after a read reset.
- A recovery entry can raise a settled journal charge. The first actual
  settlement ends the exception that permits a later charge reduction.
- Acquisition diagnostics use a status received before a body read fails.

## Round 7

Budget journal replay skips JSON objects with a missing or unrecognized `event`,
a missing, blank, or non-string `id`, or a missing or invalid `usd`. Valid entries
around a skipped line still contribute to the total. A settlement is applied
only after a valid reserve for the same id, so a settlement without a prior
reserve cannot add a charge or halt the budget. Skipped lines stay in the journal.

## Round 6

The feature extractor and the collision hash no longer look up `sum`, `len`,
`map`, `json.dumps`, `hashlib.sha256`, or the hex reader by name when they
run. Those callables are default arguments, captured when the function was
defined. Assigning `features.sum`, `features.len`, `json.dumps`,
`hashlib.sha256`, or `provenance._hex_from` after import leaves the live
vector and the live lookup on the captured objects, so a long prompt stays
out of the cheap tier and a feature twin stays `feature_collision`. The
certificate now also hashes `co_names`, nested code names, constants,
free variables, and the fingerprint of those defaults. Replacing `__code__`
with a renamed global, or replacing the defaults themselves, misses the warm
digest cache and fails the certificate (`routing_unavailable`, strong). A
subnormal threshold and a swapped code object still fail closed the way round
5 describes.

An HTTP 429 body without priceable usage followed by `httpx.ReadError` settles
as a zero-cost refusal if the body arrived complete. For SSE, a complete event
with a nonempty data payload followed by a complete `[DONE]` qualifies. Bare
`data` fields contribute empty values, so two in one event produce a newline.
The released hold (`cost_basis: rate_limit_without_usage`) leaves room for the
strong fallback to reserve. A truncated 429 keeps `status: transport_error` and
`http_status: 429` on a reset. When complete, priceable usage was received, the
meter settles at that usage even after an interruption. Otherwise, truncated
reads, timeouts, cancellations, other transport errors and HTTP 200 with missing
usage keep the reservation.

Cheap responses are text only, including a tool call that sits beside a clean
delta or message. A choice-level `tool_calls` or `function_call`, a `message`
tool call next to a text delta, and a delta tool call next to a clean message
fall back to strong before any client byte. An SSE comment that parses as a
tool-call payload does too. A `: keep-alive` comment alongside a complete text
event is accepted. A standalone initial keep-alive chunk fails because the
first chunk must validate by itself. Assistant text that merely contains the
word `tool_calls` is still text.

Opening a budget journal no longer lets the last JSON object for an id replace
the charged amount with a smaller one. A later reserve cannot zero a settled
id. A later settle cannot undercut a settle that was not an orphan recovery;
if it is larger, the charge rises. An orphan-recovery settle
(`recovered: unsettled_reservation`) can still be replaced by a later actual
settlement, including a lower one. That is the process which still held the
reservation recording the real cost after another open closed the orphan. When
the owner supplies the same `recovered` metadata, the writer preserves it and
adds `orphan_recovery: false` so replay applies the actual charge. Rows without
this flag still use the original recovery marker. A non-numeric `usd` (`string`,
`null`, array), a boolean, a negative, or a non-finite number is ignored and
is not copied into a new settle line, so the rest of the file still opens and
`charged` stays a sum of real dollars. Round 7 superseded this round's handling
of missing IDs. Current replay skips those JSON objects and preserves their lines.

A finished HTTP 429 whose usage object is split across SSE `data:` lines is
priced from the joined event, the same way the stream checker joins `data:`
lines. The attempt settles at that usage instead of the zero used when no
usage object was found.

## Round 5

The serving certificate now follows the live feature extractor and the live collision
lookup. `extractor_digest` caches on the code object and hashes the feature names, the
source `inspect.getsource` reads from that code object, and `co_code`. Assigning
`__code__` after startup therefore misses the warm entry. `router_identity` records
`lookup_sha256` from the `content_hash` that `policy.route` actually calls, and it
refuses to certify when that function is not the one that keyed `zero_regret_features`.
A code object that still reports the original source and the same `co_code` is
indistinguishable from the calibrated extractor. Because the digest includes bytecode,
a certificate is bound to the interpreter that built it: CPython 3.12 and 3.13 do not
share `co_code` for the same source.

`certified_lambda` returns the always-strong threshold `1.0` when the raw CRC threshold
is subnormal, and when it is exactly zero without a normalized positive failure score.
`CalibrationArtifact.threshold` applies the same subnormal clamp to a value stored in
the file. Exact zero is unchanged when a normalized score with positive regret shows
that epsilon accepts that risk. `crc_lambda` is unchanged, so replay numbers that call
it directly are unchanged. Normal values such as `1e-300` and `1e-9` are left on the
raw threshold; the hole this closes is the subnormal range, down to `5e-324`.

A 429 read to clean EOF settles at a known zero (`cost_basis: rate_limit_without_usage`)
when no priceable usage was received, even if the body is malformed. That hold
could previously make the strong fallback's reserve raise `Live budget exhausted`
on a tight study budget. For SSE or multiple JSON values, the meter checks complete
payloads newest first and uses the first one it can price. A later unpriceable
usage object can leave an earlier one as the basis. An interrupted read can still
settle at priceable usage received before the error. A truncated 429 reset retains
`status: transport_error` and `http_status: 429`, and holds the reservation if no
usage could be priced. Timeouts, cancellations and other transport errors without
priceable usage, as well as successful HTTP 200 responses with missing usage, keep
the reservation. One reserve covers one attempt.

Cheap chat completions and SSE frames are text only. A message may contain `role` and
`content`; a tool-call finish reason or a tool-call field is an invalid cheap response
and falls back to strong before any client byte. The provider reads the rest of a
stream before returning it. A later tool call still falls back. A disconnect or
deadline after a buffer that is still a complete text stream replays that prefix and
then surfaces the stream error, which the gateway turns into an SSE error event
without splicing in the strong model. The client does not see cheap tokens until that
check finishes.

Opening a budget journal settles every reserve that has no settle, at the reserved
amount, and copies `tier`, `model`, and `calibration_id` from the reserve line when
they were recorded. The dollars stay in the cap; the id becomes settled, so a crash
between reserve and settle cannot leave an invisible hold. A torn tail, the suffix
that does not parse when no later line is valid JSON, is fsynced to
`<journal>.quarantine` before the intact prefix replaces the ledger. A bad line with
a valid line after it still raises, and the file is left untouched. A torn settle
line cannot be parsed, so the reopen keeps the reservation and does not apply a
`reservation_exceeded` halt that lived only in the torn bytes.

`MeteredTransport.calibration_id`, set by the study after the certificate is saved,
is written on reserves and attempt records from that point on. Acquisition reserves
are taken before that certificate exists, so those lines omit the field. The
standalone gateway has no budget journal. A running process keeps the certificate it
loaded at startup; replacing the artifact file does not retarget it.
