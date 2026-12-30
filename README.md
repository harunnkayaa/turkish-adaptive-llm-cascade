# Turkish Adaptive LLM Cascade

**Confidence-calibrated local-to-cloud model routing for Turkish text classification.**

A small model runs on the laptop and answers every request first. A separate
estimator predicts how likely that answer is to be wrong. Confident answers are
kept locally; uncertain ones are escalated to a larger "cloud" model, but only
if a data-privacy policy, which looks at the text and never at the confidence,
allows the text to leave the machine. When it does not, the request is
abstained (handed to a human) instead of leaked.

The project measures how much of the cloud model's quality each routing signal
recovers per cloud call, against a random router and a label-aware oracle, with
thresholds chosen on a calibration split and results reported once on a
held-out test split.

> Türkçe anlatım: [docs/PROJE_ANLATIMI.md](docs/PROJE_ANLATIMI.md)

```mermaid
flowchart TD
    R["Request"] --> P["Privacy policy<br/>TCKN · IBAN · phone · e-mail"]
    P --> L["Local LLM<br/>Qwen3.5-2B, MLX"]
    L --> E["Error estimator<br/>P(local answer is wrong)"]
    E --> Q{"P(wrong) ≤ threshold?"}
    Q -- yes --> A["Return local answer"]
    Q -- no --> C{"Policy allows cloud?"}
    C -- allow --> CL["Cloud LLM"]
    C -- redact mode --> RD["Cloud LLM on redacted text"]
    C -- deny --> AB["Abstain: human review"]
```

## Results

Test split, 1,000 articles. Local: Qwen3.5-2B (4-bit, MLX). Cloud: a local
Qwen3.5-9B stand-in priced as `claude-haiku-5-5` (see [Scope](#scope-what-this-project-shows-and-what-it-does-not)).
Every threshold was chosen on `calib`. Full tables: [results/REPORT.md](results/REPORT.md).

![accuracy vs cloud rate](results/accuracy_vs_cloud_rate.png)

| | Accuracy | Cloud calls | API cost / 1k requests |
|---|---|---|---|
| **A** always local | 72.5 % | 0 % | $0 |
| **B** always cloud | 84.8 % | 100 % | $0.031 |
| **C** random, same cloud rate as E+ | 75.4 % | 23.5 % | $0.007 |
| **D** max-prob, 20 % budget | 80.7 % | 23.8 % | $0.007 |
| **E** logistic, 20 % budget | 80.1 % | 23.2 % | $0.007 |
| **E+** logistic + order check, 20 % budget | **83.7 %** | 23.5 % | $0.007 |
| **E+**, target mode (within 1 pp of B on calib) | 84.4 % | 41.1 % | $0.013 (58 % less than B; 47 % with electricity) |
| Oracle at 23.5 % cloud | 89.7 % | 23.5 % | – |

**Findings**

1. **Any confidence signal beats random routing by a wide margin.** At a 20 %
   budget, D is +5.9 pp over random (95 % CI +3.9 to +8.0).
2. **The pre-registered headline method did not beat the raw signal.** E
   (logistic regression on one pass) is −0.6 pp against D at 20 % (CI −1.8 to
   +0.6) and has the same AUROC (0.79 vs 0.78). The 2B model's own option
   probability is already well calibrated (ECE 0.034), so the extra one-pass
   features have nothing to correct.
3. **Isotonic calibration cannot change which requests are escalated.** It is a
   monotone map of max-prob, so at any budget it sends exactly the same requests
   as D. Its curve lies on D's. Calibration changes the numbers a router
   reports, not the decisions it makes.
4. **Asking twice with the options reversed is the signal that works.** The
   2B model changes its answer under reordering on 29 % of test articles. E+
   raises error-detection AUROC from 0.79 to 0.85 and gains +3.6 pp over E at
   a 20 % budget (CI +1.8 to +5.5). It recovers 58 % of the oracle's gain over
   random, against 37 % for D. The cost is a second local forward pass
   (p50 latency 2.0 s → 3.0 s on this laptop).
5. **A cascade can match always-cloud at about half the calls.** 49 test
   articles are answered correctly by the 2B model and wrongly by the 9B model,
   so escalating everything is not free of errors. In target mode, E+ reaches
   84.4 % with 41 % of requests going to the cloud.
6. **The error estimate is slightly optimistic out of sample.** For the answers
   E+ keeps locally at a 20 % budget, it predicts 87.4 % accuracy; the realized
   value is 85.5 %. Every estimator overestimates kept accuracy by 1.5–2.4 pp,
   in line with `calib` (74.6 %) being an easier split than `test` (72.5 %).

![reliability](results/reliability.png)

### Success criteria

Targets were set in the project brief. Both methods run at the target-mode
threshold chosen on `calib`. "Inconclusive" means the 95 % bootstrap interval
contains the target. Local electricity is included in the cost.

| Criterion | Target | E (one pass) | E+ (order check) |
|---|---|---|---|
| Accuracy vs. always-cloud | loss ≤ 2 pp | pass, +0.5 pp | pass, −0.4 pp |
| Macro-F1 vs. always-cloud | loss ≤ 2 pp | pass, +0.6 pp | pass, −0.2 pp |
| Cloud calls avoided | ≥ 30 % | pass, 46 % | pass, 59 % |
| ECE lower than raw confidence | yes | **inconclusive**, 0.011 higher | **inconclusive**, 0.002 higher |
| Brier lower than raw confidence | yes | **inconclusive**, 0.001 lower | pass, 0.029 lower |
| Total cost saving | ≥ 20 % | pass, 38 % | pass, 47 % |
| Identifiers sent to cloud, deny policy | 0 | pass, 0 | pass, 0 |

The calibration hypothesis did not hold for ECE: the raw signal was already at
0.034, and neither estimator lowered it. These checks, Macro-F1, end-to-end
latency and local cost were added after the first evaluation. They reuse its
cached predictions and thresholds, so no routing choice changed.

**Local compute is cheap to run but not free to own.** The 47 % saving counts
electricity only (assumed 20 W, $0.15/kWh). A dedicated $600 machine written off
over 36 months would need about 1.16 million requests a month to pay for itself
at Haiku 5.5 prices, while it can serve about 0.63 million at the measured speed.
At Sonnet 5.6 prices it needs about 47,000. At the cheapest API prices, the
argument for a cascade is a machine you already own, or privacy.
Try other prices in [results/simulator.html](results/simulator.html) (open it in a browser).

**Privacy stress test.** 204 of the 1,000 test articles carry one synthetic,
checksum-valid identifier. The detector finds all 204 and flags none of the
796 clean ones. Same estimator (E+) and threshold, 20 % budget:

| Router | Accuracy | Answered | Cloud calls | Identifiers sent to cloud |
|---|---|---|---|---|
| No policy | 83.7 % | 100 % | 23.7 % | **53 requests** |
| Deny → abstain | 79.7 % (84.2 % of answered) | 94.7 % | 18.4 % | 0 |
| Deny → keep local answer | 81.0 % | 100 % | 18.4 % | 0 |
| Redact → cloud | 83.8 % | 100 % | 23.7 % | 0 |

Without a policy, a confidence router leaks exactly the sensitive requests it
is unsure about: 53 of them here. Denying them costs 2.7 pp (local fallback) or
5.3 % of requests handed to a human (abstain). Masking the identifier before the
call costs nothing on this task, because a topic label does not depend on a
TCKN or an IBAN. On tasks that need the identifier, redaction would not be free.

## What is compared

| Method | Routing signal | Extra local cost |
|---|---|---|
| **A** always local | – | – |
| **B** always cloud | – | – |
| **C** random | coin flip at the same cloud rate | – |
| **D** uncalibrated confidence | `1 − max option probability` | – |
| **E** calibrated error probability | logistic regression on max-prob, margin, entropy, probability mass on the options, prompt length; trained on a separate split | – |
| **E+** E + order consistency | E's features plus a second pass with the option list reversed (agreement, support, JS divergence) | one more forward pass |
| E-isotonic (ablation) | isotonic regression of max-prob | – |
| **Oracle** | knows the labels; routes fixable requests first | analysis only |

Method E (one pass) was fixed as the headline method before the test split was
read, so the comparison with D is at equal local cost. E+ is reported as an
extension because it doubles local compute. E did not beat D; that result is
reported as measured.

## Protocol

* **Data.** [TTC4900](https://huggingface.co/datasets/savasy/ttc4900): 4,900
  Turkish news articles, 7 balanced categories (siyaset, dünya, ekonomi, kültür,
  sağlık, spor, teknoloji). 361 exact duplicates are removed (one text appeared
  with two labels and is dropped), leaving 4,538. The dataset card lists the
  license as *unknown*, so the data is downloaded by the user and never
  redistributed in this repository.
* **Splits** (stratified, disjoint, seed 42): `fit` 900 trains the error
  estimators, `calib` 500 selects every routing threshold, `test` 1,000 is
  reported once. No choice is made on `test`.
* **Prompt.** One Turkish instruction, the article truncated to its first 120
  words (title + lead), the seven categories as a numbered list, "answer with
  the number only". Local and cloud see the identical prompt.
* **Scoring.** No sampling: the next-token distribution at the answer position
  is read and restricted to the tokens `1`…`7`. This gives a full probability
  vector per request, plus the share of probability that falls on valid options.
* **Operating points.** (1) Fixed cloud budgets of 10/20/30 %: the threshold is
  the calib quantile of each method's score. (2) Target mode: the cheapest
  threshold whose calib accuracy is within 1 pp of always-cloud.
* **Metrics.** System accuracy, cloud-call rate, cost per 1k requests, error
  detection (AUROC), calibration (ECE with equal-mass bins, Brier), the share
  of the oracle's gain over random that a router recovers, paired bootstrap CIs
  (2,000 resamples) for accuracy differences.
* **Privacy stress test.** The test split is copied and 20 % of the rows get one
  synthetic, checksum-valid identifier (TCKN, IBAN, Turkish mobile number or
  e-mail) inserted inside the visible part of the text. Four routers are run
  with the same estimator and threshold: no policy, deny→abstain,
  deny→keep local answer, redact→cloud.

## Privacy policy

`cascade/privacy.py` detects four structured identifiers with validation
(TCKN checksum, IBAN mod-97, Turkish mobile format, e-mail). It returns one of
`allow` / `redacted` / `deny` before the local model runs, and the router
consults it only when it wants to escalate, so a low confidence score can never
push a sensitive request out. The guarantee is tested with a spy cloud client
that must receive zero calls (`tests/test_router_api.py`).

## Run it

Apple Silicon Mac, Python 3.11.

```bash
make setup          # venv with MLX, the Anthropic SDK and pytest
make data           # download TTC4900, write splits
make local          # 2B model on all splits, both option orders (cached, resumable)
make cloud          # cloud tier on calib/test + privacy variants (cached, resumable)
make evaluate       # results/REPORT.md, metrics.json, figures, simulator.html
make test
```

Inference results are appended to `runs/cache/*.jsonl` as they are produced, so
an interrupted run resumes where it stopped, and `make evaluate` never calls a
model.

**Using a real API as the cloud tier.** The default cloud tier is a stand-in
(see Scope). To run against Claude instead, sign in with `ant auth login` (or
set `ANTHROPIC_API_KEY`) and pass a model:

```bash
make cloud evaluate CLOUD=anthropic:claude-haiku-5-5
```

This sends 1,908 short requests, some of them carrying the synthetic identifiers
of the stress test. With the 1,024-token output cap it costs about $1 at most at
the listed Haiku 5.5 price. Failed calls are not cached, so running the command
again retries only those, and five failures in a row stop the run.

### HTTP service

```bash
make serve
curl -s localhost:8000/classify -H 'content-type: application/json' \
  -d '{"text": "galatasaray deplasmanda üç golle kazandı"}'
```

The response carries the label, the route (`local`, `cloud`, `abstain`,
`local_fallback`), the estimated error probability, the threshold, the policy
decision and the detected identifier kinds. Environment variables:
`CASCADE_CLOUD` (`standin:…`, `anthropic:…`, `none`), `CASCADE_ON_PII`
(`deny`/`redact`), `CASCADE_ON_DENY` (`abstain`/`local`).

## Scope: what this project shows and what it does not

**Contributions**

* A routing comparison for a closed-label Turkish task where every method is
  scored on the same cached predictions, with thresholds selected on a separate
  split and confidence intervals on the differences.
* A check of what calibration buys a router: on this model it changes the
  reported probabilities (and their out-of-sample error is measured), not the
  routing decisions.
* Prompt-order consistency as a routing signal for small models, measured
  separately because it costs a second pass.
* A privacy layer that is decided on the text alone, independent of model
  confidence, with abstention as the fallback and a measured cost in coverage.
* A reproducible, offline, resumable pipeline and a tested HTTP service.

**Not claimed**

* **The cloud tier is a stand-in.** No API credentials were used for the
  reported numbers: the "cloud" model is Qwen3.5-9B (4-bit) running locally.
  Its cost is priced as if it were `claude-haiku-5-5` (list price, input
  $0.10 / output $0.50 per 1M tokens) only to make the cost columns concrete.
  A commercial API would have a different accuracy, latency and price; the
  `anthropic:` backend is there to rerun the same protocol against one.
* **One dataset, one task type.** 7-way news-topic classification. Free-text
  generation is out of scope on purpose: its correctness cannot be scored
  reliably without another model as a judge.
* **Labels are taken as given.** Some TTC4900 categories overlap (politics vs.
  world, economy vs. politics), so part of the residual error is label noise.
* **The PII detector covers structured identifiers only**, not names,
  addresses or free-text health information, and the stress test uses
  synthetic values inserted into news text.
* **Latency is a laptop measurement** (MacBook, M4, 16 GB, battery, Low Power
  Mode on), and the cloud latency is the stand-in's, not a network API's. It is
  reported for relative comparison only.
* **Local cost rests on assumptions.** Power draw, electricity price and hardware
  price are inputs (`LocalCost` in `cascade/criteria.py`), not measurements.
* No model is trained or fine-tuned; the only learned components are the small
  estimators on top of the local model's outputs.

## Repository layout

```
cascade/
  data.py         dedup + stratified splits
  prompt.py       shared prompt, answer parsing
  mlx_scorer.py   option-token scoring with MLX (one forward pass)
  cloud.py        cloud tier: MLX stand-in or Anthropic SDK
  privacy.py      identifier detection, redaction, policy, synthetic PII
  estimators.py   features, D, E, E+, isotonic ablation
  metrics.py      routing curves, oracle, ECE, bootstrap
  runner.py       cached, resumable inference
  evaluate.py     the experiment
  criteria.py     success criteria, total cost, latency, break-even
  report.py       REPORT.md + figures
  simulator.py    simulator.html from the measured curve
  router.py       online router
  api.py          FastAPI service
tests/            unit tests (no model needed)
results/          REPORT.md, metrics.json, curves, figures
```

## License

Code: MIT. The dataset is not included; check its terms before use.
