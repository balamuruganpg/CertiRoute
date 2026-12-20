"""Regressions for exact calibration losses, extrema, and interval replay."""

import json
import math
import socket
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

import pytest

from certiroute.calibration.artifact import (
    CalibrationArtifact,
    CalibrationRow,
    DataProvenance,
    build_artifact,
)
from certiroute.calibration.crc import certified_lambda, crc_lambda
from certiroute.calibration.losses import regret
from certiroute.config import GatewayConfig, load_config
from eval import shift
from eval.exact_values import (
    ExactFloat,
    endpoint_exceeds,
    exact_fraction,
    exact_record,
    restore_exact_fields,
)
from eval.repeated import (
    ScoredRow,
    StudyConfig,
    mean_interval,
    policy_metrics,
    summarize,
    write_draws,
)
from eval.sensitivity import (
    POLICIES,
    SensitivityConfig,
    aggregate,
    empirical_lambda,
    summarize_cell,
)


@pytest.mark.parametrize(
    "epsilon, expected_threshold", [(0.75, 0.5), (math.nextafter(0.75, 1), 0.0)]
)
def test_artifact_calibration_retains_fractional_regret(epsilon, expected_threshold):
    fields = load_config(Path("configs/offline.yaml")).model_dump(mode="json")
    fields["router"] = {"kind": "length_v1"}
    fields["calibration"].update(allowed_epsilons=[epsilon], default_epsilon=epsilon)
    config = GatewayConfig.model_validate(fields)
    qc, qs = 3 * 2**-55, math.nextafter(0.5, 1)
    row = CalibrationRow(
        request={"messages": [{"role": "user", "content": "x" * 1000}]},
        q_cheap=qc,
        q_strong=qs,
    )
    artifact = build_artifact(
        [row],
        config,
        DataProvenance(
            sources=["local arithmetic example"], sha256="a" * 64, collected_at=datetime.now(UTC)
        ),
    )
    scored = ScoredRow("cal", 0.5, 0.5, qc, qs, 1.0, 2.0)
    threshold = certified_lambda([scored.score], [scored.regret], epsilon)
    assert artifact.threshold(epsilon) == threshold == expected_threshold
    reloaded = CalibrationArtifact.model_validate_json(artifact.model_dump_json())
    assert reloaded.threshold(epsilon) == expected_threshold
    loss = regret(qs, qc)
    assert loss == 0.5
    assert (
        exact_fraction(loss) == exact_fraction(scored.regret) == Fraction(1, 2) + Fraction(1, 2**55)
    )
    assert (1 + exact_fraction(loss)) / 2 - Fraction(0.75) == Fraction(1, 2**56)


@pytest.mark.parametrize("value", [Fraction("-1e-340"), 1 + Fraction(1, 2**54)])
@pytest.mark.parametrize("score", [0.0, 0.5])
def test_empirical_control_rejects_retained_out_of_bounds_losses(value, score):
    loss = ExactFloat(value)
    assert 0 <= loss <= 1
    assert not 0 <= exact_fraction(loss) <= 1
    with pytest.raises(ValueError, match="Regrets"):
        crc_lambda([score], [loss], 0.5)
    with pytest.raises(ValueError, match="losses"):
        empirical_lambda([score], [loss], 0.5)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("replay_draws", [False, True])
def test_repeated_max_regret_preserves_exact_extremum(reverse, replay_draws, tmp_path):
    rows = [
        ScoredRow("lo", 0.5, 0.5, 0.0, 0.5, 1.0, 2.0),
        ScoredRow("hi", 0.5, 0.5, 3 * 2**-55, math.nextafter(0.5, 1), 1.0, 2.0),
    ]
    if reverse:
        rows.reverse()
    draws = [
        {
            "policies": [
                dict(policy_metrics([row], [1.0]), policy=p, epsilon=0.5)
                for p in ("CertiRoute", "random-score-CRC")
            ]
        }
        for row in rows
    ]
    if replay_draws:
        path = tmp_path / "draws.jsonl"
        write_draws(path, draws)
        draws = [json.loads(line) for line in path.read_text().splitlines()]
    summaries, _ = summarize(draws, [0.5], StudyConfig(repeats=2))
    expected = Fraction(18014398509481985, 36028797018963968)
    for summary in summaries:
        restored = restore_exact_fields(json.loads(json.dumps(summary)), "max_regret")
        assert summary["max_regret"] == restored["max_regret"] == 0.5
        assert exact_fraction(summary["max_regret"]) == expected
        assert exact_fraction(restored["max_regret"]) == expected


@pytest.mark.parametrize("replay_inputs", [False, True])
def test_saved_sensitivity_ranges_retain_exact_endpoints(replay_inputs):
    study = SensitivityConfig(
        training_seeds=[0, 1], ranking_seeds=[0], calibration_sizes=[1], test_size=2, repeats=2
    )
    cells, pairs = [], []
    inputs = [(0.0, 0.5, 0.0), (3 * 2**-55, math.nextafter(0.5, 1), 2e-320)]
    for seed, (qc, qs, cc) in enumerate(inputs):
        rows = [
            ScoredRow("tiny", 0.5, 0.5, qc, qs, cc, 1e-320),
            ScoredRow("large", 0.5, 0.5, qc, qs, 1e16, 1e16),
        ]
        cheap = policy_metrics(rows, [1.0, 1.0])
        strong = policy_metrics(rows, [0.0, 0.0])
        diff = exact_fraction(cheap["savings_vs_strong"]) - exact_fraction(
            strong["savings_vs_strong"]
        )
        for policy, metric in zip(POLICIES, (cheap, cheap, strong), strict=True):
            cell = summarize_cell([dict(metric, threshold=0.5)] * 2, 0.5, study, 6)
            cells.append(
                dict(cell, training_seed=seed, policy=policy, calibration_size=1, epsilon=0.5)
            )
        pairs.append(
            exact_record(
                dict(
                    calibration_size=1,
                    epsilon=0.5,
                    mean_savings_advantage=ExactFloat(diff),
                    paired_ci_bonferroni=mean_interval([diff, diff]),
                ),
                "mean_savings_advantage",
            )
        )

    if replay_inputs:
        cells, pairs = json.loads(json.dumps((cells, pairs)))
    summaries, advantages = aggregate(cells, pairs, study, [0.5])
    regrets = [Fraction(1, 2), Fraction(1, 2) + Fraction(1, 2**55)]
    total_strong = Fraction(1e16) + Fraction(1e-320)
    savings = sorted((Fraction(1e-320) - Fraction(cc)) / total_strong for _, _, cc in inputs)
    for record, field, expected in (
        (summaries[0], "seed_mean_regret_range", regrets),
        (summaries[0], "seed_mean_savings_range", savings),
        (advantages[0], "seed_pair_range", savings),
    ):
        restored = restore_exact_fields(json.loads(json.dumps(record)), field)
        assert [exact_fraction(x) for x in record[field]] == expected
        assert [exact_fraction(x) for x in restored[field]] == expected
        assert json.dumps(restored[field]) == json.dumps(record[field])
    assert savings[0] < 0 < savings[1]


def test_exact_list_sidecars_preserve_mixed_values_and_old_records():
    # A denominator too large for Python's default integer-to-string conversion
    # also exercises the same fallback already used for scalar sidecars.
    large = Fraction(10**5000, 10**5000 + 1)
    field = "range"
    original = [0.5, ExactFloat(large), ExactFloat(Fraction("-1e-340"))]
    record = exact_record({field: original}, field)
    assert record[field + "_exact"][0] is None
    saved = json.loads(json.dumps(record))
    restored = restore_exact_fields(saved, field)
    assert [exact_fraction(x) for x in restored[field]] == [
        Fraction(1, 2),
        large,
        Fraction("-1e-340"),
    ]
    assert json.dumps(restored[field]) == json.dumps(original)
    assert exact_record(restored, field) == record
    legacy = {field: [0.0, 0.5]}
    assert restore_exact_fields(legacy, field) == legacy
    assert exact_record(legacy, field) == legacy


def test_saved_shift_interval_retains_non_rejection_decision(tmp_path, monkeypatch):
    paths = (
        Path("data/eval/gsm8k/paired.jsonl"),
        Path("configs/offline.gsm8k.yaml"),
        Path("configs/pricing.gsm8k.yaml"),
    )
    fields = load_config(paths[1]).model_dump(mode="json")
    epsilon = 1 / 3
    fields["calibration"].update(allowed_epsilons=[epsilon, 2 / 3], default_epsilon=epsilon)
    config = GatewayConfig.model_validate(fields)

    def forbidden(*args, **kwargs):
        raise AssertionError("No network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(shift, "load_config", lambda _: config)
    out = tmp_path / "shift"
    shift.run(*paths, out, shift.ShiftConfig(seed=0, repeats=2, calibration_size=5, test_size=3))
    saved = json.loads((out / "results.json").read_text())
    row = next(
        r
        for r in saved["summaries"]
        if (r["direction"], r["arm"], r["epsilon"])
        == (
            "short-to-long",
            "target-recalibrated",
            epsilon,
        )
    )
    draws = [json.loads(line) for line in (out / "draws.jsonl").read_text().splitlines()]
    risks = [
        exact_fraction(restore_exact_fields(policy, "regret")["regret"])
        for draw in draws
        for policy in draw["policies"]
        if all(policy[k] == row[k] for k in ("direction", "arm", "epsilon"))
    ]
    assert risks == [Fraction(1, 3)] * 2
    field = "regret_ci_bonferroni"
    restored = restore_exact_fields(row, field)
    assert row[field] == restored[field] == [epsilon, epsilon]
    assert row["non_rejection"] is False
    assert all(endpoint_exceeds(value, epsilon) for value in restored[field])
    assert row["non_rejection"] == (not endpoint_exceeds(restored[field][0], epsilon))
