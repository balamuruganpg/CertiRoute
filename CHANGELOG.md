# Changelog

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

An HTTP 429 whose body does not contain a priceable usage object settles at a known
zero (`cost_basis: rate_limit_without_usage`) instead of keeping the full reservation.
That hold was large enough, on a tight study budget, to make the strong fallback's
reserve raise `Live budget exhausted` after the cheap attempt had already been refused.
A 429 body that is SSE or more than one JSON value is scanned for complete JSON
objects, and the last usage object is priced. A truncated body is not completed and
does not become a priced 429: status stays `transport_error`, `http_status` stays 429,
and the reservation is kept. Timeouts, cancellations, other transport errors, and HTTP
200 responses with missing usage still keep the reservation. One reserve is still one
attempt.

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
