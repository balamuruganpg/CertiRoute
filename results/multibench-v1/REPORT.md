# Multi-benchmark CRC study

Frozen real pairs; historical modeled costs, not bills. Target regret: 5%.
CertiRoute rows use `certified_lambda` and the zero-regret collision map.

| Task | Policy | Quality | Regret | USD/1k | Savings |
|---|---|---:|---:|---:|---:|
| gsm8k | cheap-only | 63.83% | 29.109% | 0.261 | 98.03% |
| gsm8k | strong-only | 85.83% | 0.000% | 13.266 | 0.00% |
| gsm8k | CertiRoute | 83.79% | 4.709% | 10.487 | 20.95% |
| arc | cheap-only | 83.69% | 13.146% | 0.021 | 97.65% |
| arc | strong-only | 95.60% | 0.000% | 0.911 | 0.00% |
| arc | CertiRoute | 90.94% | 4.823% | 0.542 | 40.48% |
| mbpp | cheap-only | 82.08% | 5.392% | 0.280 | 91.61% |
| mbpp | strong-only | 81.17% | 0.000% | 3.343 | 0.00% |
| mbpp | CertiRoute | 81.66% | 3.463% | 1.349 | 59.64% |
| equal-task portfolio | cheap-only | 76.53% | 15.882% | 0.188 | 96.79% |
| equal-task portfolio | strong-only | 87.53% | 0.000% | 5.840 | 0.00% |
| equal-task portfolio | CertiRoute | 85.47% | 4.332% | 4.126 | 29.35% |

The study uses 40% for training and divides the remaining pool between calibration and test on each of 1,000 seeded draws. Costs per request are averaged before portfolio savings are calculated.

The table above shows the current replay. The [archived v1 results](results.json) retain the earlier policy's full epsilon grid and baseline metrics. The archived CertiRoute rows no longer reproduce with the current code. Use the [reproduction commands](../../docs/MULTIBENCH.md#reproduce-offline) to generate the current full grid and baselines. The [study guide](../../docs/MULTIBENCH.md) documents provenance, scoring, split rules and limitations.
