"""Metrics for routing quality, error detection and calibration."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

LOCAL, CLOUD, ABSTAIN = 0, 1, 2


def system_outcome(route: np.ndarray, local_ok: np.ndarray, cloud_ok: np.ndarray) -> dict:
    """route[i] in {LOCAL, CLOUD, ABSTAIN}; an abstained request counts as not answered."""
    answered = route != ABSTAIN
    correct = np.where(route == LOCAL, local_ok, np.where(route == CLOUD, cloud_ok, False))
    n = len(route)
    return {
        "accuracy": float(correct.mean()),
        "coverage": float(answered.mean()),
        "selective_accuracy": float(correct[answered].mean()) if answered.any() else float("nan"),
        "cloud_rate": float((route == CLOUD).mean()),
        "abstain_rate": float((route == ABSTAIN).mean()),
        "n": n,
    }


def route_by_threshold(score: np.ndarray, threshold: float, cloud_allowed: np.ndarray | None = None,
                       on_deny: str = "abstain") -> np.ndarray:
    """Send to cloud when score > threshold; if cloud is not allowed, abstain (or keep local)."""
    want_cloud = score > threshold
    allowed = np.ones_like(want_cloud) if cloud_allowed is None else cloud_allowed
    fallback = ABSTAIN if on_deny == "abstain" else LOCAL
    return np.where(~want_cloud, LOCAL, np.where(allowed, CLOUD, fallback))


def threshold_for_budget(score: np.ndarray, budget: float) -> float:
    """Threshold that routes (about) `budget` share of requests to the cloud."""
    if budget <= 0:
        return np.inf
    if budget >= 1:
        return -np.inf
    return float(np.quantile(score, 1 - budget, method="higher") - 1e-12)


def cascade_curve(score: np.ndarray, local_ok: np.ndarray, cloud_ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy when the k highest-score requests go to the cloud, k = 0..n (ties broken by order)."""
    order = np.argsort(-score, kind="stable")
    gain = (cloud_ok.astype(int) - local_ok.astype(int))[order]
    acc = (local_ok.sum() + np.concatenate([[0], np.cumsum(gain)])) / len(score)
    rate = np.arange(len(score) + 1) / len(score)
    return rate, acc


def oracle_curve(local_ok, cloud_ok):
    """Knows the labels: routes fixable requests (local wrong, cloud right) first, never harmful ones."""
    score = (~local_ok & cloud_ok) * 2.0 + (~local_ok & ~cloud_ok) * 1.0
    return cascade_curve(score, local_ok, cloud_ok)


def random_accuracy(rate, local_ok, cloud_ok):
    return local_ok.mean() + rate * (cloud_ok.mean() - local_ok.mean())


def normalized_area(rate, acc, local_ok, cloud_ok, max_rate=0.5) -> float:
    """Area between the curve and random routing over [0, max_rate], divided by the oracle's area."""
    def area(a):
        m = rate <= max_rate + 1e-12
        return np.trapezoid(a[m] - random_accuracy(rate[m], local_ok, cloud_ok), rate[m])

    o_rate, o_acc = oracle_curve(local_ok, cloud_ok)
    return float(area(acc) / area(o_acc))


def ece(prob: np.ndarray, outcome: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-mass bins (prob = predicted P(outcome))."""
    order = np.argsort(prob)
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(prob) * abs(prob[b].mean() - outcome[b].mean()) for b in bins if len(b)))


def error_detection(p_err: np.ndarray, wrong: np.ndarray) -> dict:
    return {
        "auroc": float(roc_auc_score(wrong, p_err)),
        "ece": ece(p_err, wrong.astype(float)),
        "brier": float(np.mean((p_err - wrong) ** 2)),
        "mean_pred_error": float(p_err.mean()),
        "actual_error": float(wrong.mean()),
    }


def paired_bootstrap(a_correct: np.ndarray, b_correct: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """95% CI of accuracy(a) - accuracy(b) on the same examples."""
    rng = np.random.default_rng(seed)
    d = a_correct.astype(float) - b_correct.astype(float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    return {
        "diff": float(d.mean()),
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
        "p_le_0": float((boots <= 0).mean()),
    }
