"""Turn the local model's output into a routing score: an estimate of P(local answer is wrong).

Method D: uncalibrated confidence -> score = 1 - max option probability.
Method E: a calibrated error-probability model trained on a held-out `fit` split.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import N_LABELS

EPS = 1e-9


def features(p: np.ndarray, p_rev: np.ndarray | None, option_mass: np.ndarray, n_tokens: np.ndarray) -> dict:
    """p, p_rev: (n, K) option probabilities (canonical and reversed option order)."""
    srt = np.sort(p, axis=1)[:, ::-1]
    f = {
        "max_prob": srt[:, 0],
        "margin": srt[:, 0] - srt[:, 1],
        "entropy": -(p * np.log(p + EPS)).sum(1) / np.log(N_LABELS),
        "log_option_mass": np.log(option_mass + EPS),
        "log_tokens": np.log(n_tokens),
    }
    if p_rev is not None:
        avg = (p + p_rev) / 2
        f["order_agree"] = (p.argmax(1) == p_rev.argmax(1)).astype(float)
        f["avg_max_prob"] = avg.max(1)
        # P(pred | other order): how much the second pass supports the first answer
        f["support_rev"] = p_rev[np.arange(len(p)), p.argmax(1)]
        m = avg
        kl = lambda a, b: (a * (np.log(a + EPS) - np.log(b + EPS))).sum(1)
        f["js_div"] = 0.5 * kl(p, m) + 0.5 * kl(p_rev, m)
    return f


def feature_matrix(f: dict, names: list[str]) -> np.ndarray:
    return np.column_stack([f[n] for n in names])


BASE_FEATURES = ["max_prob", "margin", "entropy", "log_option_mass", "log_tokens"]
CONSISTENCY_FEATURES = ["order_agree", "avg_max_prob", "support_rev", "js_div"]


class MaxProbScore:
    """Method D: no training, raw (uncalibrated) 1 - max probability."""

    name = "D_maxprob"

    def fit(self, f, wrong):
        return self

    def predict_error(self, f) -> np.ndarray:
        return 1.0 - f["max_prob"]


class IsotonicMaxProb:
    """Ablation: max probability, isotonic-calibrated into P(wrong)."""

    name = "E_isotonic"

    def fit(self, f, wrong):
        # error rate falls as confidence rises, so fit a non-decreasing map on 1 - max_prob
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1, increasing=True)
        self.iso.fit(1.0 - f["max_prob"], wrong)
        return self

    def predict_error(self, f):
        x = 1.0 - f["max_prob"]
        # the step function has plateaus; a negligible raw-score term orders requests inside them
        return self.iso.predict(x) + 1e-6 * x


class LogisticErrorModel:
    """Method E: logistic regression on confidence features -> calibrated P(wrong)."""

    def __init__(self, feature_names: list[str], name: str, C: float = 1.0):
        self.feature_names = feature_names
        self.name = name
        self.C = C

    def fit(self, f, wrong):
        X = feature_matrix(f, self.feature_names)
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=1000))
        self.clf.fit(X, wrong)
        return self

    def predict_error(self, f):
        return self.clf.predict_proba(feature_matrix(f, self.feature_names))[:, 1]

    def coefficients(self) -> dict:
        lr = self.clf[-1]
        return dict(zip(self.feature_names, lr.coef_[0].round(3).tolist()))


def default_estimators(with_consistency: bool) -> list:
    ests = [
        MaxProbScore(),
        IsotonicMaxProb(),
        LogisticErrorModel(BASE_FEATURES, "E_logreg"),
    ]
    if with_consistency:
        ests.append(LogisticErrorModel(BASE_FEATURES + CONSISTENCY_FEATURES, "E_logreg+order"))
    return ests
