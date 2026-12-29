# Offline pipeline

Run the complete local fixture pipeline with:

    python -m eval.offline --out results/my-offline-run

It learns a logistic predictor on local prompt features, builds CRC calibration,
then replays held-out requests through the gateway for cheap-only, strong-only
and every configured CertiRoute epsilon. No external calls or keys are needed.

See [OFFLINE_EVALUATION.md](../docs/OFFLINE_EVALUATION.md) for input formats,
split isolation, provenance, output files and limitations.

Individual commands:
- python -m eval.make_fixture: generate simulated paired arithmetic observations.
- python -m eval.fit_router: fit JSON weights on the disjoint training dataset.
- python -m eval.calibrate: calibrate the loaded learned predictor on calibration data.
- python -m eval.monitor_reference: score unlabeled in-scope prompts into a frozen
  reference for the gateway's opt-in score monitor (see
  [DEVELOPMENT.md](../docs/DEVELOPMENT.md#online-score-shift-monitor-opt-in)).
- python -m eval.offline: fit, calibrate, compare and report all policies locally.

The fixture uses simulated outputs, token counts and prices. The implemented
studies include a [G1 repeated GSM8K replay](../docs/GSM8K_REPEATED.md),
[multi-benchmark baselines and plots](../docs/MULTIBENCH.md),
[length-shift experiments](../docs/GSM8K_SHIFT.md), a [drift replay](../docs/DRIFT.md),
and a [metered live collection](../docs/LIVE_MEASUREMENT.md) with a verified
snapshot. [EVALUATION.md](../EVALUATION.md) tracks the larger guarantee study and
remaining experiments.
