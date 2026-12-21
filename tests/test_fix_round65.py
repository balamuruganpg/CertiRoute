"""Regressions for interval replay and sensitivity plot arithmetic."""

import hashlib
import json
import math
from fractions import Fraction

import pytest

from eval import drift, multibench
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
    evaluate_draw,
    mean_interval,
    policy_metrics,
    summarize,
)
from eval.sensitivity import SensitivityConfig, aggregate, summarize_cell


def test_saved_drift_interval_retains_non_rejection_decision(tmp_path):
    epsilon = 0.05
    qs = math.nextafter(epsilon, 1.0)
    qc = 3 * (qs - epsilon) / 4
    loss = Fraction(qs) - Fraction(qc)
    assert loss == Fraction(epsilon) + Fraction(1, 2**59)

    source = tmp_path / "source"
    source.mkdir()
    rows = [
        ScoredRow(str(i), 0.5, 0.5, 1.0, 1.0, 1.0, 2.0)
        if i < 300
        else ScoredRow(str(i), 0.5, 0.5, qc, qs, 1.0, 2.0)
        for i in range(600)
    ]
    domains = {"long": list(range(300)), "short": list(range(300, 600))}
    (source / "pool-scores.json").write_text(json.dumps([r.to_record() for r in rows]))
    (source / "split-manifest.json").write_text(json.dumps({"domain_indices": domains}))
    hashes = {
        name: hashlib.sha256((source / name).read_bytes()).hexdigest()
        for name in ("pool-scores.json", "split-manifest.json")
    }
    (source / "results.json").write_text(json.dumps({"hashes": hashes}))

    out = tmp_path / "drift"
    result = drift.run(source, out, repeats=2)
    saved = json.loads((out / "results.json").read_text())
    draws = [json.loads(line) for line in (out / "long-to-short.jsonl").read_text().splitlines()]
    assert [
        exact_fraction(restore_exact_fields(d["before"], "regret")["regret"]) for d in draws
    ] == [loss, loss]
    field = "regret_ci_family6"
    live = result["summaries"][0]["before"]
    disk = saved["summaries"][0]["before"]
    assert live[field] == disk[field] == [epsilon, epsilon]
    assert all(endpoint_exceeds(value, epsilon) for value in live[field])
    assert disk["non_rejection"] is False
    restored = restore_exact_fields(disk, field)
    assert all(endpoint_exceeds(value, epsilon) for value in restored[field])
    assert disk[field + "_endpoint_directions"] == [1, 1]
    for live_summary, saved_summary in zip(result["summaries"], saved["summaries"], strict=True):
        for arm in drift.ARMS:
            restored = restore_exact_fields(saved_summary[arm], field)
            assert (
                live_summary[arm]["non_rejection"]
                == restored["non_rejection"]
                == (not endpoint_exceeds(restored[field][0], epsilon))
            )


def test_saved_multibench_family16_retains_non_rejection_decision(tmp_path, monkeypatch):
    epsilon = 0.05
    qs = math.nextafter(epsilon, 1.0)
    qc = 3 * (qs - epsilon) / 4
    cal = [ScoredRow(str(i), 0.5, 0.5, 1.0, 1.0, 1.0, 2.0) for i in range(19)]
    cal.append(ScoredRow("nonzero", 0.5, 0.5, 0.0, 0.01, 1.0, 2.0))
    test = [ScoredRow("a", 0.5, 0.5, qc, qs, 1.0, 2.0)]
    study = StudyConfig(repeats=2)
    policies = evaluate_draw(cal, test, multibench.EPSILONS, study, per_request=True)
    draws = [{"repeat": i, "policies": policies} for i in range(2)]

    def run_task(name, *_):
        summaries, _ = summarize(draws, multibench.EPSILONS, study)
        return {"task": name, "summaries": summaries, "draws": draws}

    def target(task):
        return next(
            s for s in task["summaries"] if s["policy"] == "CertiRoute" and s["epsilon"] == epsilon
        )

    monkeypatch.setattr(multibench, "run_task", run_task)
    out = tmp_path / "multi"
    result = multibench.run(tmp_path, out, repeats=2)
    saved = json.loads((out / "results.json").read_text())
    assert [task["task"] for task in saved["tasks"]] == [
        "gsm8k",
        "arc",
        "mbpp",
        "equal-task portfolio",
    ]
    field = "regret_ci_family16"
    for live_task, saved_task in zip(result["tasks"], saved["tasks"], strict=True):
        live, disk = target(live_task), target(saved_task)
        assert live[field] == disk[field] == [epsilon, epsilon]
        assert all(endpoint_exceeds(v, epsilon) for v in live[field])
        assert disk["non_rejection_family16"] is False
        restored = restore_exact_fields(disk, field, "regret_ci_bonferroni")
        assert all(endpoint_exceeds(v, epsilon) for v in restored["regret_ci_bonferroni"])
        assert all(endpoint_exceeds(v, epsilon) for v in restored[field])
        assert disk[field + "_endpoint_directions"] == [1, 1]
        assert disk["non_rejection_family16"] == (not endpoint_exceeds(restored[field][0], epsilon))


def _render_sensitivity_case(tmp_path, monkeypatch, rows, learned_p, random_p):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl-config"))
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("numpy")
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from eval.plot_sensitivity import render

    study = SensitivityConfig(
        training_seeds=[0],
        ranking_seeds=[0],
        calibration_sizes=[1],
        test_size=len(rows),
        repeats=2,
    )
    learned, random = (policy_metrics(rows, p) for p in (learned_p, random_p))
    diff = exact_fraction(learned["savings_vs_strong"]) - exact_fraction(
        random["savings_vs_strong"]
    )
    cells = [
        dict(
            summarize_cell([dict(metric, threshold=0.5)] * 2, 0.5, study, 3),
            training_seed=0,
            calibration_size=1,
            epsilon=0.5,
            policy=policy,
        )
        for policy, metric in (("CRC", learned), ("no-CRC", learned), ("random-CRC", random))
    ]
    pair = exact_record(
        {
            "calibration_size": 1,
            "epsilon": 0.5,
            "mean_savings_advantage": ExactFloat(diff),
            "paired_ci_bonferroni": mean_interval([diff, diff]),
        },
        "mean_savings_advantage",
    )
    summaries, advantages = aggregate(cells, [pair], study, [0.5])
    path = tmp_path / "results.json"
    path.write_text(
        json.dumps(
            {
                "kind": "offline_calibration_seed_sensitivity",
                "study": study.model_dump(),
                "epsilons": [0.5],
                "summaries": summaries,
                "advantages": advantages,
                "baselines": [dict(cells[0], policy="cheap-only")],
            }
        )
    )

    matrices, lines, annotations = [], [], []
    imshow, plot, annotate = Axes.imshow, Axes.plot, Axes.annotate

    def capture_image(self, values, *args, **kwargs):
        matrices.append(values.tolist())
        return imshow(self, values, *args, **kwargs)

    def capture_line(self, *args, **kwargs):
        if kwargs.get("label") in ("Random-mix reference", "Learned + CRC"):
            lines.append((kwargs["label"], args[0], args[1]))
        return plot(self, *args, **kwargs)

    def capture_annotation(self, text, xy, *args, **kwargs):
        annotations.append(xy)
        return annotate(self, text, xy, *args, **kwargs)

    monkeypatch.setattr(Axes, "imshow", capture_image)
    monkeypatch.setattr(Axes, "plot", capture_line)
    monkeypatch.setattr(Axes, "annotate", capture_annotation)
    monkeypatch.setattr(Figure, "savefig", lambda *args, **kwargs: None)
    with matplotlib.rc_context():
        render(path, tmp_path / "plots")
    return json.loads(path.read_text()), matrices, lines, annotations


def test_sensitivity_plot_retains_exact_ranking_advantage(tmp_path, monkeypatch):
    rows = [
        ScoredRow("a", 0.5, 0.5, 0.0, 1.0, 1e16, 0.5),
        ScoredRow("b", 0.5, 0.5, 0.0, 1.0, 0.0, 0.5),
    ]
    saved, matrices, _, _ = _render_sensitivity_case(
        tmp_path, monkeypatch, rows, [1.0, 1.0], [1.0, 0.0]
    )
    field = "mean_savings_vs_strong"
    learned, random = (
        next(s for s in saved["summaries"] if s["policy"] == p)["by_training_seed"][0]
        for p in ("CRC", "random-CRC")
    )
    assert learned[field] == random[field] == -1e16
    assert exact_fraction(restore_exact_fields(learned, field)[field]) == -9999999999999999
    assert exact_fraction(restore_exact_fields(random, field)[field]) == Fraction(
        -19999999999999999, 2
    )
    assert saved["advantages"][0]["mean_savings_advantage"] == 0.5
    assert matrices == [[[50.0]]]


def test_sensitivity_plot_retains_exact_normalized_cost(tmp_path, monkeypatch):
    rows = [ScoredRow("r", 0.5, 0.5, 0.0, 1.0, 1.0, 1e17)]
    saved, _, lines, annotations = _render_sensitivity_case(
        tmp_path, monkeypatch, rows, [1.0], [1.0]
    )
    field = "mean_savings_vs_strong"
    summary = saved["summaries"][0]
    assert summary[field] == 1.0
    assert 1 - exact_fraction(restore_exact_fields(summary, field)[field]) == Fraction(1, 10**17)
    assert ("Random-mix reference", [0, 1.0], [1, 1e-17]) in lines
    assert ("Learned + CRC", [1.0], [1e-17]) in lines
    assert annotations == [(1.0, 1e-17)]
