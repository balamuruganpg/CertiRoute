# Drift detection and recalibration replay

| Shift | Detection | No-shift alarms | Before regret | Recalibrated regret |
|---|---:|---:|---:|---:|
| long-to-short | 100.0% | 0.0% | 20.215% | 4.799% |
| short-to-long | 100.0% | 0.1% | 0.039% | 4.874% |

The target is 5%. The replay checks for an alert after 100 requests. On an alert, it serves strong while acquiring 100 further paired audits, then evaluates on 100 disjoint target requests. The saved split files list IDs for draw zero in each direction. A rerun produces per-draw logs with metrics, costs, detector-policy outcomes and partition checksums. The seeded loop reconstructs every partition from the input pool. Aggregate results include adjusted intervals. See the [drift guide](../../docs/DRIFT.md).
