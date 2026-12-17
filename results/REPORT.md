# Results

Local: `mlx-community/Qwen3.5-2B-4bit` · Cloud: `standin:mlx-community/Qwen3.5-9B-4bit` · cost priced as `claude-haiku-5-5`  
Splits: fit 900 / calib 500 / test 1000

## Baselines (test)

| Method | Accuracy | Cloud calls | Cost / 1k requests |
|---|---|---|---|
| A always local | 72.5% | 0% | $0 |
| B always cloud | 84.8% | 100% | $0.0306 |

Local accuracy with the option list reversed: 71.2%.  
Headroom on test: fixable 172, harmful 49, both_wrong 103, both_right 676

## Error detection (test)

| Estimator | AUROC | ECE | Brier | mean predicted error | actual error |
|---|---|---|---|---|---|
| D_maxprob | 0.783 | 0.034 | 0.161 | 30.2% | 27.5% |
| E_isotonic | 0.783 | 0.038 | 0.162 | 27.9% | 27.5% |
| E_logreg | 0.791 | 0.046 | 0.160 | 27.8% | 27.5% |
| E_logreg+order | 0.854 | 0.036 | 0.133 | 27.2% | 27.5% |

## Fixed cloud budgets (threshold chosen on calib, applied to test)

| Budget | Method | Accuracy | Cloud rate | Random @ same rate | Oracle @ same rate | Gap closed | Cost / 1k |
|---|---|---|---|---|---|---|---|
| 10% | D_maxprob | 77.5% | 12.1% | 74.0% | 84.6% | 0.33 | $0.0038 |
| 10% | E_isotonic | 77.5% | 12.1% | 74.0% | 84.6% | 0.33 | $0.0038 |
| 10% | E_logreg | 76.9% | 11.4% | 73.9% | 83.9% | 0.30 | $0.0036 |
| 10% | E_logreg+order | 78.2% | 9.5% | 73.7% | 82.0% | 0.54 | $0.0030 |
| 20% | D_maxprob | 80.7% | 23.8% | 75.4% | 89.7% | 0.37 | $0.0074 |
| 20% | E_isotonic | 80.7% | 23.8% | 75.4% | 89.7% | 0.37 | $0.0074 |
| 20% | E_logreg | 80.1% | 23.2% | 75.4% | 89.7% | 0.33 | $0.0074 |
| 20% | E_logreg+order | 83.7% | 23.5% | 75.4% | 89.7% | 0.58 | $0.0074 |
| 30% | D_maxprob | 82.4% | 33.4% | 76.6% | 89.3% | 0.46 | $0.0104 |
| 30% | E_isotonic | 82.4% | 33.4% | 76.6% | 89.3% | 0.46 | $0.0104 |
| 30% | E_logreg | 82.1% | 33.5% | 76.6% | 89.3% | 0.43 | $0.0106 |
| 30% | E_logreg+order | 84.4% | 33.7% | 76.6% | 89.2% | 0.62 | $0.0105 |

## Paired bootstrap (test, 2000 resamples, accuracy difference)

| Budget | Comparison | Δ accuracy | 95% CI |
|---|---|---|---|
| 10% | E_logreg_vs_D | -0.6 pp | [-1.5, +0.4] |
| 10% | D_vs_random | +3.6 pp | [+1.9, +5.3] |
| 10% | E_logreg+order_vs_E_logreg | +1.3 pp | [-0.2, +2.9] |
| 20% | E_logreg_vs_D | -0.6 pp | [-1.8, +0.6] |
| 20% | D_vs_random | +5.9 pp | [+3.9, +8.0] |
| 20% | E_logreg+order_vs_E_logreg | +3.6 pp | [+1.8, +5.5] |
| 30% | E_logreg_vs_D | -0.3 pp | [-1.3, +0.7] |
| 30% | D_vs_random | +6.4 pp | [+4.2, +8.7] |
| 30% | E_logreg+order_vs_E_logreg | +2.3 pp | [+0.8, +3.9] |

## Target mode: cheapest routing within 1 pp of always-cloud (target 84.2% on calib)

| Method | Test accuracy | Test cloud rate | Cost saving vs always-cloud |
|---|---|---|---|
| D_maxprob | 85.3% | 53.1% | 46.4% |
| E_isotonic | 85.3% | 53.1% | 46.4% |
| E_logreg | 85.3% | 53.9% | 44.8% |
| E_logreg+order | 84.4% | 41.1% | 58.0% |

## Area under the accuracy curve (0–50% cloud), share of the oracle's gain over random

| Method | Normalized area |
|---|---|
| D_maxprob | 0.416 |
| E_isotonic | 0.416 |
| E_logreg | 0.406 |
| E_logreg+order | 0.582 |

## Privacy stress test (204 of 1000 test rows carry synthetic PII; estimator E_logreg+order, budget 20%)

Detector recall on injected rows: 100.0%; false-positive rate on clean rows: 0.0%.

| Router | Accuracy | Coverage | Cloud rate | Abstain | PII sent to cloud unredacted |
|---|---|---|---|---|---|
| no_policy | 83.7% | 100.0% | 23.7% | 0.0% | 53 |
| deny_then_abstain | 79.7% | 94.7% | 18.4% | 5.3% | 0 |
| deny_then_local | 81.0% | 100.0% | 18.4% | 0.0% | 0 |
| redact_then_cloud | 83.8% | 100.0% | 23.7% | 0.0% | 0 |
| B_always_cloud_no_policy | 85.1% | 100.0% | 100.0% | 0.0% | 204 |

Local latency on this Mac: one pass p50 1970 ms / p95 5664 ms; two passes p50 2967 ms.

![accuracy vs cloud rate](accuracy_vs_cloud_rate.png)

![reliability](reliability.png)

