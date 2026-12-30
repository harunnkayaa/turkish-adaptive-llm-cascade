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

## Success criteria (target-mode operating points, test)

| Method | Accuracy | Macro-F1 | Cloud calls | Cost / 1k incl. electricity | p50 | p95 |
|---|---|---|---|---|---|---|
| A_always_local | 72.5% | 72.2% | 0.0% | $0.0020 | 2.0 s | 5.7 s |
| B_always_cloud | 84.8% | 84.6% | 100.0% | $0.0306 | 4.3 s | 9.6 s |
| D_maxprob | 85.3% | 85.1% | 53.1% | $0.0184 | 4.7 s | 11.7 s |
| E_isotonic | 85.3% | 85.1% | 53.1% | $0.0184 | 4.7 s | 11.7 s |
| E_logreg | 85.3% | 85.1% | 53.9% | $0.0189 | 4.8 s | 11.8 s |
| E_logreg+order | 84.4% | 84.3% | 41.1% | $0.0163 | 5.4 s | 14.2 s |

Cloud latency is the 9B stand-in on the same laptop, not an API.

| Criterion | Target | E_logreg | E_logreg+order |
|---|---|---|---|
| Accuracy vs. always-cloud | loss <= 2 pp | **pass** +0.5 pp [-0.5 pp, +1.5 pp] | **pass** -0.4 pp [-1.4 pp, +0.6 pp] |
| Macro-F1 vs. always-cloud | loss <= 2 pp | **pass** +0.6 pp [-0.5 pp, +1.6 pp] | **pass** -0.2 pp [-1.3 pp, +0.8 pp] |
| Cloud calls avoided | >= 30% | **pass** 46.1% [42.9%, 49.1%] | **pass** 58.9% [55.7%, 62.1%] |
| ECE reduction vs. raw confidence | > 0 | **inconclusive** -0.0114 [-0.0416, +0.0144] | **inconclusive** -0.0018 [-0.0257, +0.0246] |
| Brier reduction vs. raw confidence | > 0 | **inconclusive** +0.0013 [-0.0036, +0.0056] | **pass** +0.0290 [+0.0185, +0.0394] |
| Cost saving incl. local electricity | >= 20% | **pass** 38.2% [34.9%, 41.2%] | **pass** 46.8% [43.4%, 50.0%] |
| Identifiers sent to cloud (deny policy) | 0 | **pass** 0 | **pass** 0 |

## Does local compute pay for itself? (E_logreg+order)

Assumed, not measured: 20 W while running, $0.15/kWh, a $600 machine written off over 36 months. Same routing at every price; the accuracy of the pricier models was not measured. One machine can serve about 627,077 requests a month at the measured latency.

| Cloud price list | Always cloud / 1k | Cascade / 1k (electricity only) | Saving | Requests/month to repay the machine | Within its capacity? |
|---|---|---|---|---|---|
| claude-opus-5-6 | $1.2253 | $0.5178 | 57.7% | 23,556 | yes |
| claude-sonnet-5-6 | $0.6126 | $0.2606 | 57.5% | 47,343 | yes |
| claude-haiku-5-5 | $0.0306 | $0.0163 | 46.8% | 1,163,098 | no |

Local latency on this Mac: one pass p50 1970 ms / p95 5664 ms; two passes p50 2967 ms.

![accuracy vs cloud rate](accuracy_vs_cloud_rate.png)

![reliability](reliability.png)

