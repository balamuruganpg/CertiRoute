"""Offline G1: freeze one router, repeat calibration/test splits, compare baselines."""

import argparse
import asyncio
import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist, mean, variance
from typing import Any

import yaml
from pydantic import Field, model_validator

from certiroute.calibration.artifact import DataProvenance, build_artifact, save_artifact
from certiroute.calibration.crc import certified_lambda
from certiroute.config import (
    ConfigModel,
    GatewayConfig,
    IntegerNotBool,
    NumberNotBool,
    load_config,
    load_yaml,
)
from certiroute.provenance import content_hash
from certiroute.router.features import extract_features
from certiroute.router.policy import certification
from certiroute.router.predictor import LearnedPredictor, save_weights
from eval.exact_values import (
    ExactFloat,
    IntervalEndpoint,
    endpoint_exceeds,
    exact_fraction,
    exact_mean,
    exact_record,
    format_percent,
    restore_exact_fields,
    scaled_float,
)
from eval.fit_router import fit_router
from eval.fixtures import read_fixture, read_pricing
from eval.manifest import read_manifest
from eval.offline import code_provenance, compare, dataset_for, split_rows, write_json

METRIC_FIELDS = ("regret", "quality", "cost_usd", "savings_vs_strong", "strong_fraction")


class StudyConfig(ConfigModel):
    repeats: IntegerNotBool = Field(default=1000, ge=2)
    seed: IntegerNotBool = Field(default=42, ge=0)
    calibration_size: IntegerNotBool | None = Field(default=None, gt=0)
    fixed_threshold: NumberNotBool = Field(default=0.5, ge=0, le=1)
    random_probabilities: list[NumberNotBool] = Field(
        default_factory=lambda: [0.1, 0.25, 0.5, 0.75, 0.9]
    )
    confidence: NumberNotBool = Field(default=0.95, gt=0, lt=1)

    @model_validator(mode="after")
    def check_probabilities(self) -> "StudyConfig":
        values = self.random_probabilities
        if not values or len(values) != len(set(values)) or any(not 0 < p < 1 for p in values):
            raise ValueError("Random probabilities must be distinct and strictly between 0 and 1.")
        return self


@dataclass(frozen=True)
class ScoredRow:
    id: str
    score: float
    random_score: float
    q_cheap: float
    q_strong: float
    cheap_cost: float
    strong_cost: float
    feature_key: str = ""
    prompt_key: str = ""

    @property
    def regret(self) -> float:
        return ExactFloat(max(Fraction(0), Fraction(self.q_strong) - Fraction(self.q_cheap)))

    def to_record(self) -> dict[str, Any]:
        """Persist modeled costs alongside their float views for downstream replay."""
        return exact_record(asdict(self), "cheap_cost", "strong_cost")

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "ScoredRow":
        return cls(**restore_exact_fields(record, "cheap_cost", "strong_cost"))


def draw_split(size: int, n_cal: int, seed: int, repeat: int) -> tuple[list[int], list[int]]:
    if not 0 < n_cal < size:
        raise ValueError("Calibration and test must both be nonempty.")
    order = list(range(size))
    random.Random(int(content_hash(["g1-shuffle-v1", seed, repeat]), 16)).shuffle(order)
    return order[:n_cal], order[n_cal:]


def policy_metrics(
    rows: list[ScoredRow], probabilities: list[float], *, per_request: bool = False
) -> dict[str, float]:
    """Exact routing expectations, with total or per-request cost in USD."""
    if not rows or len(rows) != len(probabilities):
        raise ValueError("Need matching nonempty rows and probabilities.")
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Invalid cheap-routing probability.")
    # Keep weighted terms and totals exact until the final ratios and means are computed.
    strong_cost = cost = quality = regret = strong_count = Fraction(0)
    for row, p in zip(rows, probabilities, strict=True):
        cheap_weight = Fraction(p)
        strong_weight = 1 - cheap_weight
        row_strong_cost = exact_fraction(row.strong_cost)
        strong_cost += row_strong_cost
        cost += cheap_weight * exact_fraction(row.cheap_cost) + strong_weight * row_strong_cost
        quality += cheap_weight * Fraction(row.q_cheap) + strong_weight * Fraction(row.q_strong)
        regret += cheap_weight * exact_fraction(row.regret)
        strong_count += strong_weight
    if strong_cost <= 0:
        raise ValueError("Positive strong baseline cost required.")
    return {
        "quality": ExactFloat(quality / len(rows)),
        "regret": ExactFloat(regret / len(rows)),
        "cost_usd": ExactFloat(cost / len(rows) if per_request else cost),
        "savings_vs_strong": ExactFloat(1 - cost / strong_cost),
        "strong_fraction": ExactFloat(strong_count / len(rows)),
    }


def evaluate_draw(
    calibration: list[ScoredRow],
    test: list[ScoredRow],
    epsilons: list[float],
    study: StudyConfig,
    *,
    per_request: bool = False,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    def add(policy: str, probabilities: list[float], **parameters: Any) -> None:
        metrics = policy_metrics(test, probabilities, per_request=per_request)
        results.append({"policy": policy, **parameters, **metrics})

    add("cheap-only", [1.0] * len(test))
    add("strong-only", [0.0] * len(test))
    add(
        "fixed-threshold",
        [float(r.score > study.fixed_threshold) for r in test],
        threshold=study.fixed_threshold,
    )
    for probability in study.random_probabilities:
        add("random-mix-expected", [probability] * len(test), probability=probability)
    regrets = [r.regret for r in calibration]
    covered = _zero_regret_features(calibration)
    for policy, attribute in (("CertiRoute", "score"), ("random-score-CRC", "random_score")):
        for epsilon in epsilons:
            threshold = certified_lambda(
                [getattr(r, attribute) for r in calibration], regrets, epsilon
            )
            if policy == "CertiRoute":
                probabilities = [
                    float(
                        certification(
                            row.score, threshold, row.feature_key, row.prompt_key, covered
                        )[0]
                        == "cheap"
                    )
                    for row in test
                ]
            else:
                probabilities = [float(getattr(r, attribute) > threshold) for r in test]
            add(policy, probabilities, epsilon=epsilon, threshold=threshold)
    return results


def _zero_regret_features(calibration: list[ScoredRow]) -> dict[str, list[str]]:
    """Feature vectors whose calibrated prompts were all regret 0."""
    grouped: dict[str, list[ScoredRow]] = defaultdict(list)
    for row in calibration:
        if row.feature_key:
            grouped[row.feature_key].append(row)
    return {
        key: sorted({row.prompt_key for row in rows})
        for key, rows in grouped.items()
        if all(row.regret == 0 for row in rows)
    }


def _endpoint_float(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _rational_endpoint(value: Fraction) -> IntervalEndpoint:
    rounded = _endpoint_float(value)
    return IntervalEndpoint(rounded, (value > rounded) - (value < rounded))


def _bounded_endpoint(low: Fraction, high: Fraction) -> IntervalEndpoint | None:
    """Round a strictly bounded endpoint once its float and direction are known."""
    rounded = _endpoint_float(low)
    if rounded.hex() == _endpoint_float(high).hex():
        if low >= rounded:
            return IntervalEndpoint(rounded, 1)
        if high <= rounded:
            return IntervalEndpoint(rounded, -1)
    return None


def _interval_endpoints(center: Fraction, half_squared: Fraction) -> tuple[float, float]:
    # sqrt(p/q) = sqrt(p*q)/q. Handle rational roots exactly, including
    # endpoints that land on a float rounding midpoint.
    denominator = half_squared.denominator
    radicand = half_squared.numerator * denominator
    root = math.isqrt(radicand)
    if root * root == radicand:
        half = Fraction(root, denominator)
        return _rational_endpoint(center - half), _rational_endpoint(center + half)

    # Bound the irrational root by refining integer square roots until both
    # bounds give the same rounded endpoints and their exact comparison to
    # that float (including the sign of zero).
    precision = 0
    while True:
        low = Fraction(root, denominator << precision)
        high = Fraction(root + 1, denominator << precision)
        lower = _bounded_endpoint(center - high, center - low)
        upper = _bounded_endpoint(center + low, center + high)
        if lower is not None and upper is not None:
            return lower, upper
        precision = max(64, precision * 2)
        root = math.isqrt(radicand << (2 * precision))


def _small_confidence_quantile(confidence: float) -> Fraction:
    # Near zero the central normal quantile is x + x**3/6 + O(x**5),
    # where x = confidence * sqrt(pi/2). The omitted term is below
    # float precision here. Retain the small quantile through scaling.
    sqrt_pi_over_two = Fraction("1.2533141373155002512078826424055226265")
    x = Fraction(confidence) * sqrt_pi_over_two
    return x + x**3 / 6


def _normal_quantile(tail: float) -> Fraction:
    """Evaluate the normal quantile monotonically in the lower-tail probability."""
    if not 0 < tail < 0.5:
        return Fraction(-NormalDist().inv_cdf(tail))

    # NormalDist's rational approximation can reverse adjacent float inputs
    # through roundoff. Evaluate it on a dyadic grid of probabilities with
    # 28 mantissa bits, where adjacent quantiles are well separated relative
    # to its rounding error, then interpolate between those fixed samples.
    # The grid is fine enough that interpolation error is at float precision
    # and scales with the lower tail even at very high confidence.
    mantissa, exponent = math.frexp(tail)
    grid_bits = 28
    position = math.ldexp(mantissa, grid_bits)
    index = math.floor(position)
    low_tail = math.ldexp(float(index), exponent - grid_bits)
    low_quantile = -NormalDist().inv_cdf(low_tail)
    if position == index:
        return Fraction(low_quantile)
    high_tail = math.ldexp(float(index + 1), exponent - grid_bits)
    high_quantile = -NormalDist().inv_cdf(high_tail)
    return Fraction(low_quantile + (position - index) * (high_quantile - low_quantile))


def mean_interval[Number: (float, Fraction)](
    values: list[Number],
    confidence: float = 0.95,
    comparisons: int = 1,
    bounds: tuple[float, float] | None = None,
) -> list[float]:
    """Approximate normal Monte Carlo CI, conditional on the fixed training set/pool.

    Independent random partitions, not individual prompts, are the sampling units.
    This interval does not estimate population uncertainty from acquiring new data.
    """
    if len(values) < 2 or comparisons < 1:
        raise ValueError("Need at least two draws and a positive comparison count.")
    exact_values = [exact_fraction(value) for value in values]
    center = mean(exact_values)
    if comparisons == 1 and 0 < confidence <= 1e-5:
        z = _small_confidence_quantile(confidence)
    else:
        # Use the lower tail directly to avoid rounding the CDF to one.
        z = _normal_quantile((1 - confidence) / (2 * comparisons))
        if comparisons == 1 and confidence > 1e-5:
            # The rounded CDF can produce a slightly smaller quantile just
            # above the central approximation's cutoff. Keep the join monotone.
            z = max(z, _small_confidence_quantile(1e-5))
    half_squared = z**2 * variance(exact_values) / len(values)
    lower, upper = _interval_endpoints(center, half_squared)
    if z < 0:
        lower, upper = upper, lower
    if bounds:
        if not endpoint_exceeds(lower, bounds[0]):
            lower = bounds[0]
        if endpoint_exceeds(upper, bounds[1]):
            upper = bounds[1]
    return [lower, upper]


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(exact_fraction(value) for value in values)
    position = (len(ordered) - 1) * exact_fraction(probability)
    lower = math.floor(position)
    upper = math.ceil(position)
    return float(ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower]))


def summarize(
    draws: list[dict[str, Any]], epsilons: list[float], study: StudyConfig
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[tuple[str, float | None, float | None], list[dict[str, Any]]] = defaultdict(list)
    for draw in draws:
        for row in draw["policies"]:
            row = restore_exact_fields(row, *METRIC_FIELDS)
            groups[(row["policy"], row.get("epsilon"), row.get("probability"))].append(row)
    summaries = []
    for (policy, epsilon, probability), rows in groups.items():
        risks = [r["regret"] for r in rows]
        adjusted = mean_interval(risks, study.confidence, len(epsilons), (0, 1))
        summaries.append(
            exact_record(
                {
                    "policy": policy,
                    "epsilon": epsilon,
                    "probability": probability,
                    "repeats": len(rows),
                    "mean_regret": exact_mean(risks),
                    "regret_ci": mean_interval(risks, study.confidence, bounds=(0, 1)),
                    "regret_ci_bonferroni": adjusted,
                    "regret_quantiles": {str(p): quantile(risks, p) for p in (0.05, 0.5, 0.95)},
                    "max_regret": max(risks, key=exact_fraction),
                    "fraction_exceeding_epsilon": {
                        str(e): ExactFloat(
                            Fraction(sum(exact_fraction(risk) > e for risk in risks), len(risks))
                        )
                        for e in epsilons
                    },
                    "non_rejection": not endpoint_exceeds(adjusted[0], epsilon)
                    if epsilon is not None
                    else None,
                    "mean_quality": exact_mean(r["quality"] for r in rows),
                    "mean_cost_usd": exact_mean(r["cost_usd"] for r in rows),
                    "mean_savings_vs_strong": exact_mean(r["savings_vs_strong"] for r in rows),
                    "mean_strong_fraction": exact_mean(r["strong_fraction"] for r in rows),
                },
                "max_regret",
                "mean_cost_usd",
                "mean_savings_vs_strong",
                "mean_regret",
                "mean_quality",
                "mean_strong_fraction",
                "fraction_exceeding_epsilon",
            )
        )
    comparisons = []
    for epsilon in epsilons:
        learned = groups[("CertiRoute", epsilon, None)]
        baseline = groups[("random-score-CRC", epsilon, None)]
        differences = [
            exact_fraction(a["savings_vs_strong"]) - exact_fraction(b["savings_vs_strong"])
            for a, b in zip(learned, baseline, strict=True)
        ]
        comparisons.append(
            exact_record(
                {
                    "epsilon": epsilon,
                    "mean_savings_advantage": ExactFloat(mean(differences)),
                    "paired_ci_bonferroni": mean_interval(
                        differences, study.confidence, len(epsilons)
                    ),
                },
                "mean_savings_advantage",
            )
        )
    return summaries, comparisons


def write_draws(path: Path, draws: list[dict[str, Any]]) -> None:
    """Persist draw metrics with the precision needed to recompute their summaries."""
    with path.open("x", encoding="utf-8") as target:
        for draw in draws:
            record = {
                **draw,
                "policies": [exact_record(row, *METRIC_FIELDS) for row in draw["policies"]],
            }
            target.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def run(
    input_path: Path,
    config_path: Path,
    pricing_path: Path,
    out: Path,
    study: StudyConfig | None = None,
) -> dict[str, Any]:
    study = study or StudyConfig()
    config = load_config(config_path)
    if config.router.kind != "logistic_surface_v1":
        raise ValueError("G1 study requires the frozen learned predictor.")
    if any(
        not str(p.base_url.host).endswith(".invalid")
        for p in (config.models.cheap, config.models.strong)
    ):
        raise ValueError("Public-cache studies require .invalid replay endpoints.")
    manifest = read_manifest(input_path, config)
    pricing = read_pricing(pricing_path, config)
    rows, dropped = read_fixture(input_path, config)
    initial = split_rows(rows, study.seed)
    train, pool = initial["train"], initial["calibration"] + initial["test"]
    n_cal = study.calibration_size or (2 * len(pool) // 3)
    draw_split(len(pool), n_cal, study.seed, 0)  # Validate before writing outputs.
    out.mkdir(parents=True, exist_ok=False)
    fields = config.model_dump(mode="json")
    fields["router"]["artifact"] = str((out / "router.json").resolve())
    fields["calibration"]["artifact"] = str((out / "calibration-artifact.json").resolve())
    config = GatewayConfig.model_validate(fields)
    config_file = out / "gateway.yaml"
    config_file.write_text(yaml.safe_dump(fields, sort_keys=False), encoding="utf-8")
    train_dataset = dataset_for(train, config, manifest)
    write_json(out / "train.json", train_dataset.model_dump(mode="json"))
    weights = fit_router(
        train_dataset.rows,
        config,
        hashlib.sha256((out / "train.json").read_bytes()).hexdigest(),
        study.seed,
    )
    save_weights(weights, config.router.artifact)
    predictor = LearnedPredictor(weights)
    scored = []
    for row in pool:
        predictor.check_independent(row.request)
        scored.append(
            ScoredRow(
                id=row.id,
                score=predictor.score(extract_features(row.request)),
                random_score=int(content_hash(["random-score-v1", study.seed, row.id])[:13], 16)
                / 2**52,
                q_cheap=row.q_cheap,
                q_strong=row.q_strong,
                cheap_cost=pricing.models[config.models.cheap.model].cost(row.cheap_usage),
                strong_cost=pricing.models[config.models.strong.model].cost(row.strong_usage),
                feature_key=content_hash(extract_features(row.request)),
                prompt_key=content_hash(row.request["messages"]),
            )
        )
    write_json(out / "pool-scores.json", [row.to_record() for row in scored])
    split_manifest = {
        "train_ids": [r.id for r in train],
        "pool_ids": [r.id for r in pool],
        "dropped_ids": dropped,
        "seed": study.seed,
        "train_assignment": "First floor(0.4*N) by SHA256([seed, full messages]); fixed once.",
        "partition_algorithm": "Random(int(SHA256(['g1-shuffle-v1', seed, repeat]),16)).shuffle "
        "on pool index order; first n_cal calibration, remainder test.",
        "n_cal": n_cal,
        "n_test": len(pool) - n_cal,
        "signature_prefix_sha256": content_hash(config.router.signature_prefix),
    }
    write_json(out / "split-manifest.json", split_manifest)
    draws: list[dict[str, Any]] = []
    epsilons = config.calibration.allowed_epsilons
    for repeat in range(study.repeats):
        cal_indices, test_indices = draw_split(len(pool), n_cal, study.seed, repeat)
        draws.append(
            {
                "repeat": repeat,
                "partition_sha256": content_hash([cal_indices, test_indices]),
                "policies": evaluate_draw(
                    [scored[i] for i in cal_indices],
                    [scored[i] for i in test_indices],
                    epsilons,
                    study,
                ),
            }
        )
    write_draws(out / "draws.jsonl", draws)
    summaries, comparisons = summarize(draws, epsilons, study)

    # Verify the precomputed G1 path against real gateway routing on the first draw.
    cal_indices, test_indices = draw_split(len(pool), n_cal, study.seed, 0)
    calibration = dataset_for([pool[i] for i in cal_indices], config, manifest)
    write_json(out / "calibration.json", calibration.model_dump(mode="json"))
    write_json(
        out / "test.json",
        dataset_for([pool[i] for i in test_indices], config, manifest).model_dump(mode="json"),
    )
    artifact = build_artifact(
        calibration.rows,
        config,
        DataProvenance(
            sources=calibration.sources,
            collected_at=calibration.collected_at,
            sha256=hashlib.sha256((out / "calibration.json").read_bytes()).hexdigest(),
        ),
    )
    save_artifact(artifact, config.calibration.artifact)
    expected_thresholds = {
        str(row["epsilon"]): row["threshold"]
        for row in draws[0]["policies"]
        if row["policy"] == "CertiRoute"
    }
    if artifact.lambda_by_epsilon != expected_thresholds:
        raise ValueError("Gateway artifact and precomputed CRC thresholds disagree.")
    replay_summaries, observations = asyncio.run(
        compare([pool[i] for i in test_indices], config, config_file, pricing)
    )
    scores_by_id = {row.id: row.score for row in scored}
    for observation in observations:
        if observation["policy"] == "CertiRoute":
            threshold = expected_thresholds[str(observation["epsilon"])]
            row = next(pool[i] for i in test_indices if pool[i].id == observation["id"])
            features = extract_features(row.request)
            expected_tier, _reason = certification(
                scores_by_id[observation["id"]],
                threshold,
                content_hash(features),
                content_hash(row.request["messages"]),
                artifact.zero_regret_features,
            )
            if observation["tier"] != expected_tier:
                raise ValueError("Gateway and precomputed routing decisions disagree.")
    for actual in replay_summaries:
        expected = next(
            item
            for item in draws[0]["policies"]
            if item["policy"] == actual["policy"] and item.get("epsilon") == actual["epsilon"]
        )
        for field in ("quality", "regret", "cost_usd", "savings_vs_strong", "strong_fraction"):
            if not math.isclose(actual[field], expected[field], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Gateway and precomputed evaluation disagree: {field}")
    write_json(
        out / "gateway-check.json", {"summaries": replay_summaries, "observations": observations}
    )
    result = {
        "kind": "conditional_finite_pool_g1",
        "created_at": datetime.now(UTC).isoformat(),
        "study": study.model_dump(mode="json"),
        "epsilons": epsilons,
        "sizes": {
            "train": len(train),
            "pool": len(pool),
            "calibration": n_cal,
            "test": len(pool) - n_cal,
        },
        "config": config.model_dump(mode="json"),
        "dataset_manifest": manifest.model_dump(mode="json"),
        "pricing": pricing.model_dump(mode="json"),
        "router_sha256": weights.sha256,
        "first_draw_calibration_id": artifact.calibration_id,
        "hashes": {
            name: hashlib.sha256((out / name).read_bytes()).hexdigest()
            for name in ("draws.jsonl", "pool-scores.json", "split-manifest.json")
        },
        "pricing_sha256": hashlib.sha256(pricing_path.read_bytes()).hexdigest(),
        "code": code_provenance(),
        "summaries": summaries,
        "paired_comparisons": comparisons,
        "gateway_check": "All first-draw CRC thresholds and routing decisions agree exactly; "
        "baseline/CertiRoute metrics agree within 1e-12.",
        "inference": "Approximate normal Monte Carlo confidence intervals over independent "
        "partitions conditional on this fixed training set and finite pool. Bonferroni across "
        "the epsilon grid separately for each CRC policy and paired-comparison family. "
        "These intervals exclude uncertainty from sampling new datasets or retraining.",
        "limitations": manifest.limitations
        + [
            "Fewer than 1000 calibration examples; this implements G1 on the available pool, "
            "not the planned larger-data study or the other G2-G9 experiments.",
            "Non-rejection (adjusted lower CI <= epsilon) is not proof of validity. "
            "No live exchangeability or production guarantee is established.",
            "Random-mix rows integrate Bernoulli routing analytically: their exceedance rates "
            "refer to conditional expected regret on each split, not sampled routing coins.",
            "The old pilot has already exposed some of these benchmark rows; new features "
            "and hyperparameters were not tuned here. This is not a pristine new holdout.",
            "The random-score ranking uses one fixed seed; intervals do not include variation "
            "across alternative random rankings. Normal Monte Carlo CIs are approximate.",
        ],
    }
    write_json(out / "results.json", result)
    report = render_report(result)
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    print(report)
    return result


def render_report(result: dict[str, Any]) -> str:
    lines = [
        "# GSM8K repeated-split study",
        "",
        f"{result['study']['repeats']} independent partitions; sizes: {result['sizes']}.",
        "One frozen logistic surface-feature predictor; no tuning on calibration/test outcomes.",
        "Real cached outputs; estimated tokens and historical modeled costs; zero API calls.",
        "",
        "## Calibrated policies",
        "",
        "CI is Bonferroni-adjusted Monte Carlo uncertainty for mean regret, "
        "conditional on the pool.",
        "Non-rejection follows EVALUATION.md; it is not evidence of deployment safety.",
        "",
        "| Policy | Epsilon | Mean regret | Adjusted CI | Splits > epsilon | Accuracy | "
        "Savings | Strong fraction | Non-rejection |",
        "|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for raw in result["summaries"]:
        row = restore_exact_fields(
            raw,
            "mean_savings_vs_strong",
            "mean_quality",
            "mean_strong_fraction",
            "fraction_exceeding_epsilon",
        )
        if row["epsilon"] is None:
            continue
        low, high = row["regret_ci_bonferroni"]
        exceedance = row["fraction_exceeding_epsilon"][str(row["epsilon"])]
        lines.append(
            f"| {row['policy']} | {row['epsilon']} | {row['mean_regret']:.5f} | "
            f"[{low:.5f}, {high:.5f}] | "
            f"{format_percent(exceedance, 1)} | "
            f"{format_percent(row['mean_quality'])} | "
            f"{format_percent(row['mean_savings_vs_strong'])} | "
            f"{format_percent(row['mean_strong_fraction'])} | {row['non_rejection']} |"
        )
    lines += [
        "",
        "## Uncalibrated baselines",
        "",
        "Random mixes below are exact expectations over routing coins, not calibrated policies.",
        "The fixed-threshold baseline routes cheap iff score > "
        f"{result['study']['fixed_threshold']}.",
        "",
        "| Policy | Cheap probability | Mean regret | Accuracy | Savings |",
        "|---|---:|---:|---:|---:|",
    ]
    for raw in result["summaries"]:
        row = restore_exact_fields(raw, "mean_savings_vs_strong", "mean_quality")
        if row["epsilon"] is not None:
            continue
        probability = row["probability"] if row["probability"] is not None else "—"
        lines.append(
            f"| {row['policy']} | {probability} | "
            f"{row['mean_regret']:.5f} | "
            f"{format_percent(row['mean_quality'])} | "
            f"{format_percent(row['mean_savings_vs_strong'])} |"
        )
    lines += [
        "",
        "## Learned versus random ranking",
        "",
        "Both rankings use CRC at the same target epsilon, not necessarily the same attained risk.",
        "Random-score CRC uses a fixed label-independent hash ranking; it does not fit labels.",
        "Positive advantage means greater savings for the learned router on paired partitions.",
        "",
        "| Epsilon | Savings advantage (percentage points) | Adjusted paired CI (pp) |",
        "|---|---:|---|",
    ]
    for raw in result["paired_comparisons"]:
        row = restore_exact_fields(raw, "mean_savings_advantage", "paired_ci_bonferroni")
        advantage = row["mean_savings_advantage"]
        point = scaled_float(advantage, 100)
        low, high = row["paired_ci_bonferroni"]
        # A zero-width interval is the mean. Scale that retained rational once
        # so the endpoints match the point instead of the float view.
        if low == high == advantage and isinstance(advantage, ExactFloat):
            low_text = high_text = f"{point:.3f}"
        else:
            low_text = f"{scaled_float(low, 100):.3f}"
            high_text = f"{scaled_float(high, 100):.3f}"
        lines.append(f"| {row['epsilon']} | {point:.3f} | [{low_text}, {high_text}] |")
    lines += [
        "",
        "## Provenance and interpretation",
        "",
        result["inference"],
        "",
        result["gateway_check"],
        "",
        "Every draw, threshold and partition checksum is in draws.jsonl; risk quantiles, "
        "exceedance fractions, mean total test costs, configurations and hashes "
        "are in results.json.",
        "Partitions can be reconstructed from split-manifest.json and the pinned algorithm.",
        "",
        "Models: " + "; ".join(result["dataset_manifest"]["models"].values()) + ".",
        "Prompt: " + result["dataset_manifest"]["prompt_template"],
        "Decoding metadata: `" + json.dumps(result["dataset_manifest"]["generation"]) + "`.",
        "Pricing: " + result["pricing"]["description"],
        "Pricing source: " + str(result["pricing"]["source"]),
        "",
        "Limitations:",
        "",
        *("- " + s for s in result["limitations"]),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/eval/gsm8k-full/paired.jsonl"))
    parser.add_argument(
        "--config", type=Path, default=Path("data/eval/gsm8k-full/gateway-template.yaml")
    )
    parser.add_argument("--pricing", type=Path, default=Path("configs/pricing.gsm8k.yaml"))
    parser.add_argument("--study", type=Path, default=Path("configs/study.gsm8k.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study = StudyConfig.model_validate(load_yaml(args.study.read_text(encoding="utf-8")))
    run(args.input, args.config, args.pricing, args.out, study)


if __name__ == "__main__":
    main()
