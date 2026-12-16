"""Publish an allowlisted live snapshot and verify its metrics without provider calls."""

import argparse
import hashlib
import json
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from certiroute.provenance import content_hash
from eval.decimal_amounts import JSONFloat, parse_json_int
from eval.live import (
    _reported_dollars,
    _settle_token_usage,
    _xai_reported_dollars,
    sum_call_costs,
    summarize_calls,
)
from eval.offline import write_json

# Pinned independently of the files under verification. The digest covers the
# names and exact bytes of all four files in the reviewed live-gsm8k-v1 release.
LIVE_GSM8K_V1_SHA256 = "1e96c3fd1a1719f645feb2261af33659fd7c2d29bc3d2e97134094f957f1ea85"


def _snapshot_files(root: Path) -> dict[str, bytes]:
    required = {"results.json", "splits.json", "observations.jsonl"}
    names = {path.name for path in root.iterdir()}
    if names != required and names != required | {"REPORT.md"}:
        raise ValueError("Incomplete or unexpected live snapshot file set")
    return {name: (root / name).read_bytes() for name in names}


def _snapshot_digest(files: dict[str, bytes]) -> str:
    return content_hash({name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()})


def select(value: dict[str, Any], fields: str) -> dict[str, Any]:
    return {key: value[key] for key in fields.split() if key in value}


def export_snapshot(source: Path, out: Path) -> str:
    """Export public files and return the digest to retain separately for verification."""
    raw = (source / "results.json").read_bytes()
    original = json.loads(raw)
    if original.get("status") != "complete":
        raise ValueError("Only a complete live study can be published")
    out.mkdir(parents=True, exist_ok=False)
    report = select(
        original,
        "status created_at summaries acquisition upstream_attempts "
        "budget_charged_usd_including_prior_runs calibration_id limitations",
    )
    spec = original["spec"]
    report["spec"] = select(
        spec,
        "train calibration test seed epsilon max_tokens pricing_as_of pricing_sources pricing_note",
    )
    for tier in ("cheap", "strong"):
        if tier in spec:
            report["spec"][tier] = select(spec[tier], "base_url model input cached_input output")
    report["execution"] = select(
        original.get("execution", {}),
        "interval_seconds acquisition_429_retries resumed reused_acquisition_responses",
    )
    with (out / "observations.jsonl").open("x", encoding="utf-8") as stream:
        for item in original["observations"]:
            observation = select(
                item,
                "id policy phase status ok output latency_ms cost_usd cost_known quality regret",
            )
            attempts = []
            for attempt in item["attempts"]:
                saved = select(
                    attempt,
                    "tier ok cost_usd reserved_usd cost_known started_at "
                    "status http_status cost_basis returned_model latency_ms retry_after_seconds "
                    "cost_in_usd_ticks",
                )
                usage = attempt.get("usage")
                saved["usage"] = (
                    select(
                        usage,
                        "prompt_tokens completion_tokens total_tokens cost cost_in_usd_ticks",
                    )
                    if isinstance(usage, dict)
                    else None
                )
                if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens_details"), dict):
                    saved["usage"]["prompt_tokens_details"] = select(
                        usage["prompt_tokens_details"], "cached_tokens"
                    )
                attempts.append(saved)
            observation["attempts"] = attempts
            stream.write(json.dumps(observation, allow_nan=False) + "\n")
    splits = json.loads((source / "splits.json").read_bytes())
    write_json(out / "splits.json", select(splits, "mode train calibration test source_sha256"))
    report["publication"] = {
        "private_result_sha256": hashlib.sha256(raw).hexdigest(),
        "observations_sha256": hashlib.sha256(
            (out / "observations.jsonl").read_bytes()
        ).hexdigest(),
        "note": "Frozen live outputs and metrics; account paths, request IDs and credential "
        "configuration omitted. This snapshot is not an executable provider config.",
    }
    write_json(out / "results.json", report)
    return _snapshot_digest(_snapshot_files(out))


def verify_snapshot(root: Path, expected_sha256: str = LIVE_GSM8K_V1_SHA256) -> None:
    files = _snapshot_files(root)
    if _snapshot_digest(files) != expected_sha256:
        raise ValueError("Live snapshot checksum mismatch")
    report = json.loads(files["results.json"], parse_float=JSONFloat, parse_int=parse_json_int)
    raw = files["observations.jsonl"]
    if hashlib.sha256(raw).hexdigest() != report["publication"]["observations_sha256"]:
        raise ValueError("Observation checksum mismatch")
    observations = [
        json.loads(line, parse_float=JSONFloat, parse_int=parse_json_int)
        for line in raw.splitlines()
    ]
    splits = json.loads(files["splits.json"])
    test_ids = splits["test"]
    policies = {"cheap-only", "strong-only", "CertiRoute"}
    groups: dict[str, dict[str, Any]] = {}
    for item in observations:
        for attempt in item["attempts"]:
            usage = attempt.get("usage") or {}
            prices = report["spec"][attempt["tier"]]
            if not attempt["cost_known"]:
                cost = attempt["reserved_usd"]
            elif attempt["cost_basis"] == "xai_reported_usd_ticks":
                ticks = usage.get("cost_in_usd_ticks", attempt.get("cost_in_usd_ticks"))
                cost = _xai_reported_dollars(ticks)
                if cost is None:
                    raise ValueError("Invalid xAI tick count")
            elif attempt["cost_basis"] == "provider_reported":
                cost = _reported_dollars(usage.get("cost"))
                if cost is None:
                    raise ValueError("Invalid provider-reported cost")
            elif attempt["cost_basis"] in {
                "actual_usage_times_recorded_cache_prices",
                "uncached_input_upper_bound",
            }:
                priced = _settle_token_usage(usage, prices)
                details = usage.get("prompt_tokens_details")
                if priced is None or (
                    isinstance(details, dict)
                    and details.get("cached_tokens") is not None
                    and "cached_tokens" not in priced[2].get("prompt_tokens_details", {})
                ):
                    raise ValueError("Invalid token or cache usage")
                cost = priced[0]
            else:
                raise ValueError("Unknown cost basis in public snapshot")
            if not math.isclose(cost, attempt["cost_usd"], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError("Attempt cost does not match usage/prices/reservation")
            # Aggregate the recomputed charges before rounding, as in the live study.
            attempt["cost_usd"] = cost
        if not math.isclose(
            item["cost_usd"],
            sum_call_costs(item["attempts"]),
            rel_tol=1e-10,
            abs_tol=1e-12,
        ):
            raise ValueError("Observation cost does not match attempts")
        if item["phase"] == "test":
            group = groups.setdefault(item["id"], {})
            if item["policy"] in group:
                raise ValueError("Duplicate policy observation")
            group[item["policy"]] = item
    if len(test_ids) != len(set(test_ids)) or set(groups) != set(test_ids):
        raise ValueError("Held-out test IDs differ from frozen split")
    if set(test_ids) & set(splits["train"] + splits["calibration"]):
        raise ValueError("Held-out test split overlaps acquisition")
    for group in groups.values():
        if set(group) != policies:
            raise ValueError("Each test prompt requires all three policies")
        strong = group["strong-only"]
        for item in group.values():
            regret = max(0.0, strong["quality"] - item["quality"]) if strong["ok"] else None
            if regret != item["regret"]:
                raise ValueError("Regret does not match paired policy quality")
    for policy, summary in report["summaries"].items():
        values = [o for o in observations if o["phase"] == "test" and o["policy"] == policy]
        computed = summarize_calls(values)
        computed["quality"] = sum(v["quality"] for v in values) / len(values)
        regrets = [v["regret"] for v in values if v["regret"] is not None]
        computed["regret"] = sum(regrets) / len(regrets) if regrets else None
        computed["regret_denominator"] = len(regrets)
        for key, expected in summary.items():
            actual = computed[key]
            if type(actual) is int:
                try:
                    matches = actual == (
                        Decimal(expected.token) if isinstance(expected, JSONFloat) else expected
                    )
                except InvalidOperation:
                    matches = False
            elif actual is None and expected is None:
                matches = True
            else:
                matches = math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12)
            if not matches:
                raise ValueError(f"Metric mismatch: {policy} / {key}")
    # Re-score published test outputs against the original public GSM8K references.
    from eval.fixtures import last_integer
    from eval.multibench import load_task

    rows, _, _ = load_task("gsm8k", Path("data/eval/multibench"))
    answers = {row.id: row.expected for row in rows}
    for item in observations:
        if item["phase"] == "test":
            quality = float(item["ok"] and last_integer(item["output"]) == answers[item["id"]])
            if quality != item["quality"]:
                raise ValueError("Published quality does not match frozen output")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument(
        "--expected-sha256",
        default=LIVE_GSM8K_V1_SHA256,
        help="Trusted digest from publication (defaults to the frozen live-gsm8k-v1 release)",
    )
    args = parser.parse_args()
    if args.verify:
        verify_snapshot(args.verify, args.expected_sha256)
        print("Frozen live metrics and test-output quality verified offline; no provider calls.")
    elif args.source and args.out:
        digest = export_snapshot(args.source, args.out)
        print(f"Published snapshot: {args.out} (SHA-256: {digest})")
    else:
        parser.error("Use --verify SNAPSHOT, or --source PRIVATE_RUN --out NEW_SNAPSHOT")


if __name__ == "__main__":
    main()
