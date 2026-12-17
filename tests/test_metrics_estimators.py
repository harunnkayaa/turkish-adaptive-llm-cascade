import numpy as np

from cascade import metrics as M
from cascade.estimators import IsotonicMaxProb, LogisticErrorModel, MaxProbScore, features


def test_curve_endpoints():
    rng = np.random.default_rng(0)
    lo, co = rng.random(200) < 0.8, rng.random(200) < 0.9
    rate, acc = M.cascade_curve(rng.random(200), lo, co)
    assert acc[0] == lo.mean() and np.isclose(acc[-1], co.mean())
    o_rate, o_acc = M.oracle_curve(lo, co)
    assert (o_acc >= acc - 1e-12).all()
    assert np.isclose(o_acc.max(), (lo | co).mean())


def test_threshold_for_budget_and_routing():
    s = np.linspace(0, 1, 1000)
    t = M.threshold_for_budget(s, 0.2)
    route = M.route_by_threshold(s, t)
    assert abs((route == M.CLOUD).mean() - 0.2) < 0.005
    allowed = np.arange(1000) % 2 == 0
    r2 = M.route_by_threshold(s, t, cloud_allowed=allowed, on_deny="abstain")
    assert not ((r2 == M.CLOUD) & ~allowed).any() and (r2 == M.ABSTAIN).sum() > 0


def test_system_outcome_counts_abstain_as_unanswered():
    route = np.array([M.LOCAL, M.CLOUD, M.ABSTAIN, M.LOCAL])
    out = M.system_outcome(route, np.array([1, 0, 1, 0], bool), np.array([0, 1, 1, 0], bool))
    assert out["accuracy"] == 0.5 and out["coverage"] == 0.75 and np.isclose(out["selective_accuracy"], 2 / 3)


def test_ece_perfect_vs_overconfident():
    rng = np.random.default_rng(1)
    p = rng.random(20000)
    y = rng.random(20000) < p
    assert M.ece(p, y) < 0.02
    assert M.ece(np.clip(p * 0.3, 0, 1), y) > 0.2


def test_paired_bootstrap_detects_difference():
    a = np.ones(500, bool)
    b = np.r_[np.ones(400, bool), np.zeros(100, bool)]
    r = M.paired_bootstrap(a, b)
    assert np.isclose(r["diff"], 0.2) and r["ci_low"] > 0


def _synthetic(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, 7)) * rng.uniform(0.5, 4, size=(n, 1))
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    wrong = rng.random(n) > p.max(1) ** 0.5   # true error rate lower than raw maxprob suggests
    f = features(p, p[:, ::-1], np.full(n, 0.9), np.full(n, 250))
    return f, wrong.astype(int)


def test_calibrated_estimators_beat_raw_on_ece():
    f, w = _synthetic()
    ft, wt = _synthetic(seed=1)
    raw = MaxProbScore().fit(f, w).predict_error(ft)
    iso = IsotonicMaxProb().fit(f, w).predict_error(ft)
    lr = LogisticErrorModel(["max_prob", "margin", "entropy"], "lr").fit(f, w).predict_error(ft)
    assert M.ece(iso, wt) < M.ece(raw, wt)
    assert M.ece(lr, wt) < M.ece(raw, wt)
    assert ((0 <= lr) & (lr <= 1)).all()


def test_order_features_present_only_with_second_pass():
    p = np.full((3, 7), 1 / 7)
    assert "order_agree" not in features(p, None, np.ones(3), np.ones(3) * 10)
    assert "order_agree" in features(p, p, np.ones(3), np.ones(3) * 10)
