"""Project published study aggregates into one comparable dashboard payload."""

import datetime
import hashlib
import math
import re
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from statistics import mean
from typing import Any

from certiroute import strict_json
from certiroute.exact_values import (
    ExactFloat,
    exact_fraction,
    exact_mean,
    exact_text,
    restore_exact_fields,
    scaled_float,
)

_MEAN_FIELDS = (
    "mean_quality",
    "mean_regret",
    "mean_cost_usd",
    "mean_savings_vs_strong",
)


def _retained(value: object) -> bool:
    return isinstance(value, ExactFloat) and value.exact != Fraction(value)


def _exact_text(value: object) -> str | None:
    # str(Fraction) raises once the numerator exceeds the integer digit limit.
    return exact_text(value)


def _average(values: list[float]) -> float:
    if any(_retained(value) for value in values):
        return exact_mean(values)
    return mean(float(value) for value in values)


def _number(value: object) -> float:
    # JSON `true` is an int subclass and float() parses text: both would pass the
    # finite/bounds checks as a metric (`true` reads as perfect quality 1.0).
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Result metrics must be JSON numbers.")
    return float(value)


def _integer(value: object, minimum: int) -> int:
    # Counts and sizes are copied into the payload: `true`, 5.0 or "5" would be served
    # (and `"1000" * 5` repeats text). JSON `true` is an int subclass, so test the type.
    if type(value) is not int or value < minimum:
        raise ValueError(f"Expected a JSON integer >= {minimum}.")
    return value


def _unique_list(values: object, item: Callable[[object], object]) -> list[Any]:
    # A repeated grid value collapses in the completeness set but is listed twice.
    if not isinstance(values, list) or not values:
        raise ValueError("Expected a nonempty list.")
    checked = [item(value) for value in values]
    if len(set(checked)) != len(checked):
        raise ValueError("Expected unique list entries.")
    return values


def _epsilon(value: object) -> float:
    epsilon = _number(value)
    if not 0 < epsilon <= 1:
        raise ValueError("Epsilons must be in (0, 1].")
    return epsilon


def _iso_date(value: object) -> str:
    # fromisoformat also takes "20240626"; the pricing date is shown as written.
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("Pricing date must be YYYY-MM-DD.")
    datetime.date.fromisoformat(value)
    return value


def _cost_per_1000(cost: float, n_test: int) -> float:
    # Divide the retained rational once. A binary64 mean still mis-rounds when the
    # float view is divided and then multiplied by the display scale.
    if isinstance(cost, ExactFloat):
        return scaled_float(ExactFloat(exact_fraction(cost) / n_test), 1000)
    return float(cost) / n_test * 1000


def _percent_of_strong(cost: float, strong_cost: float) -> float | None:
    # One rounding of the retained cost ratio times 100. The test-size and
    # per-1000 scales cancel, so the quotient of two scaled floats is not used.
    strong = exact_fraction(strong_cost)
    if strong == 0:
        return None
    percent = scaled_float(ExactFloat(exact_fraction(cost) / strong), 100)
    return percent if math.isfinite(percent) else None


def _load_study(raw: bytes) -> Any:
    # Duplicate keys, NaN and Infinity are malformed: Python's last-wins parse
    # would serve a metric that another reader of the same file does not see.
    return strict_json.loads(raw)


def _checked_shift_rows(rows: object) -> list[dict[str, Any]]:
    # The client prefers `*_exact` sidecars; each must match its saved float.
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Shift summaries must be a list of objects.")
    for row in rows:
        restore_exact_fields(row, *(key[: -len("_exact")] for key in row if key.endswith("_exact")))
    return rows


def load_results(main_path: Path, shift_path: Path) -> dict[str, Any]:
    main_bytes, shift_bytes = main_path.read_bytes(), shift_path.read_bytes()
    main, shift = _load_study(main_bytes), _load_study(shift_bytes)
    if (
        main["kind"] != "offline_calibration_seed_sensitivity"
        or shift["kind"] != "offline_within_gsm8k_length_shift"
    ):
        raise ValueError("Expected sensitivity and shift study results.")
    for field in ("dataset_sha256", "models", "quality_metric", "prompt_template"):
        if main["dataset_manifest"][field] != shift["dataset_manifest"][field]:
            raise ValueError("Studies must use the same dataset, models and scoring protocol.")
    models = main["dataset_manifest"]["models"]
    if not isinstance(models, dict) or not all(isinstance(v, str) for v in models.values()):
        raise ValueError("Model identities must be strings.")
    if main["pricing"] != shift["pricing"]:
        raise ValueError("Studies must use the same pricing scenario.")
    study = main["study"]
    seeds = study["training_seeds"]
    # Positive counts and the allowed_epsilons bounds. The study configs ask for at
    # least 2 repeats, but a 1-draw synthetic study is still a well-formed file.
    _integer(study["repeats"], 1)
    _unique_list(study["calibration_sizes"], lambda n: _integer(n, 1))
    _unique_list(main["epsilons"], _epsilon)
    shift_study = shift["study"]
    if not isinstance(shift_study, dict):
        raise ValueError("Shift study must be an object.")
    for field in ("calibration_size", "test_size", "repeats"):
        if field in shift_study:  # copied as-is into the shift caption
            _integer(shift_study[field], 1)
    _iso_date(main["pricing"]["as_of"])
    _unique_list(main["dataset_manifest"]["selected_source_indices"], lambda i: _integer(i, 0))
    n_test = study["test_size"]
    # JSON `true` is an int subclass: it would divide every cost by one.
    if type(n_test) is not int or n_test <= 0:
        raise ValueError("Positive integer test size required for cost normalization.")

    def metrics(row: dict[str, Any], strong_cost: float) -> dict[str, Any]:
        for key in _MEAN_FIELDS:
            _number(row[key])
        restored = restore_exact_fields(row, *_MEAN_FIELDS)
        savings = restored["mean_savings_vs_strong"]
        values: dict[str, Any] = {
            "quality": float(restored["mean_quality"]),
            "regret": float(restored["mean_regret"]),
            "cost_per_1000": _cost_per_1000(restored["mean_cost_usd"], n_test),
            "savings": float(savings),
        }
        if any(not math.isfinite(v) for v in values.values()):
            raise ValueError("Non-finite result metric.")
        if not 0 <= values["quality"] <= 1 or not 0 <= values["regret"] <= 1:
            raise ValueError("Quality and regret must be bounded.")
        # Routed cost is a sum of per-request prices, so it is never negative and
        # savings = 1 - cost / strong cost is at most 1. Savings below 0 stay legal:
        # routing costs more than strong-only when the cheap tier is priced higher.
        if values["cost_per_1000"] < 0 or values["savings"] > 1:
            raise ValueError("Cost must be non-negative and savings at most 1.")
        values["cost_percent_of_strong"] = _percent_of_strong(
            restored["mean_cost_usd"], strong_cost
        )
        for label, source in (
            ("quality", restored["mean_quality"]),
            ("regret", restored["mean_regret"]),
            ("savings", savings),
        ):
            exact = _exact_text(source)
            if exact is not None:
                values[f"{label}_exact"] = exact
        return values

    averaged: dict[str, dict[str, float]] = {}
    for policy in ("cheap-only", "strong-only"):
        rows = [r for r in main["baselines"] if r["policy"] == policy]
        if sorted(r["training_seed"] for r in rows) != sorted(seeds):
            raise ValueError("Baseline must cover each training seed exactly once.")
        for row in rows:
            for name in _MEAN_FIELDS:
                _number(row[name])
        restored = [restore_exact_fields(row, *_MEAN_FIELDS) for row in rows]
        averaged[policy] = {key: _average([row[key] for row in restored]) for key in _MEAN_FIELDS}
    strong_cost = averaged["strong-only"]["mean_cost_usd"]
    baselines = [
        {"policy": policy, **metrics(values, strong_cost)} for policy, values in averaged.items()
    ]
    points = []
    expected = {(n, e) for n in study["calibration_sizes"] for e in main["epsilons"]}
    seen = set()
    for row in main["summaries"]:
        if row["policy"] != "CRC":
            continue
        key = (row["calibration_size"], row["epsilon"])
        if key in seen:
            raise ValueError("Duplicate operating points.")
        seen.add(key)
        cell_count = _integer(row["cell_count"], 1)
        if _integer(row["non_rejections"], 0) > cell_count:
            raise ValueError("More non-rejections than cells.")
        exceeded = restore_exact_fields(row, "fraction_exceeding_epsilon")
        point = {
            "policy": "CertiRoute",
            "calibration_size": key[0],
            "epsilon": key[1],
            "non_rejections": row["non_rejections"],
            "cell_count": row["cell_count"],
            "fraction_exceeding_epsilon": float(_number(row["fraction_exceeding_epsilon"])),
            **metrics(row, strong_cost),
        }
        exact = _exact_text(exceeded["fraction_exceeding_epsilon"])
        if exact is not None:
            point["fraction_exceeding_epsilon_exact"] = exact
        points.append(point)
    if seen != expected:
        raise ValueError("Incomplete operating points.")
    manifest = main["dataset_manifest"]
    return {
        "baselines": baselines,
        "operating_points": points,
        "epsilons": main["epsilons"],
        "calibration_sizes": study["calibration_sizes"],
        "shift": _checked_shift_rows(shift["summaries"]),
        "shift_study": shift["study"],
        "provenance": {
            "examples": len(manifest["selected_source_indices"]),
            "training_seeds": len(seeds),
            "draws": len(seeds) * study["repeats"],
            "models": {
                tier: identity.split("::")[-1] for tier, identity in manifest["models"].items()
            },
            "pricing_as_of": main["pricing"]["as_of"],
            "main_sha256": hashlib.sha256(main_bytes).hexdigest(),
            "shift_sha256": hashlib.sha256(shift_bytes).hexdigest(),
            "dataset_sha256": manifest["dataset_sha256"],
        },
    }
