"""The experiment: fit estimators on `fit`, choose thresholds on `calib`, report once on `test`.

Nothing measured on `test` feeds back into any choice: the estimator, its
features and every threshold are fixed before `test` is read.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metrics as M
from .cloud import PRICES, make_cloud_priced_as
from .criteria import evaluate_criteria
from .config import RESULTS_DIR, ROOT
from .data import text_id
from .estimators import default_estimators, features
from .privacy import CloudPermission, PrivacyPolicy, redact
from .runner import cloud_tag, load_eval_split, local_tags, read_cache

BUDGETS = [0.1, 0.2, 0.3]
HEADLINE_E = "E_logreg"           # pre-registered: same local cost as D (one forward pass)
EXTENDED_E = "E_logreg+order"     # extension: adds a second, reversed-order pass
TARGET_GAP = 0.01                 # target mode: stay within 1 pp of always-cloud accuracy (on calib)


@dataclass
class Frame:
    df: pd.DataFrame
    y: np.ndarray
    p: np.ndarray
    p_rev: np.ndarray | None
    option_mass: np.ndarray
    n_tokens: np.ndarray
    local_ms: np.ndarray
    local_rev_ms: np.ndarray | None
    cloud_pred: np.ndarray | None = None
    cloud_in: np.ndarray | None = None
    cloud_out: np.ndarray | None = None
    cloud_ms: np.ndarray | None = None

    @property
    def local_pred(self):
        return self.p.argmax(1)

    @property
    def local_ok(self):
        return self.local_pred == self.y

    @property
    def cloud_ok(self):
        return self.cloud_pred == self.y

    def feats(self):
        return features(self.p, self.p_rev, self.option_mass, self.n_tokens)


def _cloud_arrays(ids, cache):
    missing = [i for i in ids if i not in cache]
    if missing:
        raise RuntimeError(f"{len(missing)} cloud predictions missing; run `python -m cascade cloud` first")
    pred = np.array([-1 if cache[i]["pred"] is None else cache[i]["pred"] for i in ids])
    return (pred, *(np.array([cache[i][k] for i in ids]) for k in ("input_tokens", "output_tokens", "latency_ms")))


def load_frame(split: str, model: str, cloud: str | None, df: pd.DataFrame | None = None, cloud_ids=None) -> Frame:
    df = load_eval_split(split) if df is None else df
    tag, tag_rev = local_tags(model)
    loc, rev = read_cache(tag), read_cache(tag_rev)
    ids = df["id"].tolist()
    missing = [i for i in ids if i not in loc]
    if missing:
        raise RuntimeError(f"{len(missing)} local predictions missing for {split}; run `python -m cascade local`")
    have_rev = all(i in rev for i in ids)
    fr = Frame(
        df=df,
        y=df["label"].to_numpy(),
        p=np.array([loc[i]["probs"] for i in ids]),
        p_rev=np.array([rev[i]["probs"] for i in ids]) if have_rev else None,
        option_mass=np.array([loc[i]["option_mass"] for i in ids]),
        n_tokens=np.array([loc[i]["n_tokens"] for i in ids]),
        local_ms=np.array([loc[i]["latency_ms"] for i in ids]),
        local_rev_ms=np.array([rev[i]["latency_ms"] for i in ids]) if have_rev else None,
    )
    if cloud:
        fr.cloud_pred, fr.cloud_in, fr.cloud_out, fr.cloud_ms = _cloud_arrays(cloud_ids or ids, read_cache(cloud_tag(cloud)))
    return fr


def cloud_cost(fr: Frame, route: np.ndarray, priced_as: str, in_tok=None, out_tok=None) -> float:
    in_tok = fr.cloud_in if in_tok is None else in_tok
    out_tok = fr.cloud_out if out_tok is None else out_tok
    sent = route == M.CLOUD
    p_in, p_out = PRICES[priced_as]
    return float((in_tok[sent].sum() * p_in + out_tok[sent].sum() * p_out) / 1e6)


def evaluate(model: str, cloud: str, out: str | None = None) -> dict:
    out_dir = RESULTS_DIR if out is None else (ROOT / out)
    out_dir.mkdir(parents=True, exist_ok=True)
    priced_as = make_cloud_priced_as(cloud)

    fit = load_frame("fit", model, None)
    cal = load_frame("calib", model, cloud)
    test = load_frame("test", model, cloud)
    with_order = fit.p_rev is not None and cal.p_rev is not None and test.p_rev is not None

    R: dict = {"model": model, "cloud": cloud, "cost_priced_as": priced_as,
               "sizes": {"fit": len(fit.y), "calib": len(cal.y), "test": len(test.y)}}
    n = len(test.y)
    per_1k = 1000 / n

    # ---- baselines -------------------------------------------------------
    always_cloud_cost = cloud_cost(test, np.full(n, M.CLOUD), priced_as)
    R["baselines"] = {
        "A_always_local": {"accuracy": float(test.local_ok.mean()), "cloud_rate": 0.0, "cost_per_1k": 0.0},
        "B_always_cloud": {"accuracy": float(test.cloud_ok.mean()), "cloud_rate": 1.0,
                           "cost_per_1k": always_cloud_cost * per_1k},
        "calib_local_accuracy": float(cal.local_ok.mean()),
        "calib_cloud_accuracy": float(cal.cloud_ok.mean()),
        "fit_local_accuracy": float(fit.local_ok.mean()),
        "order_reversed_local_accuracy": float((test.p_rev.argmax(1) == test.y).mean()) if with_order else None,
    }
    lo, co = test.local_ok, test.cloud_ok
    R["headroom"] = {
        "fixable": int((~lo & co).sum()), "harmful": int((lo & ~co).sum()),
        "both_wrong": int((~lo & ~co).sum()), "both_right": int((lo & co).sum()),
    }

    # ---- estimators ------------------------------------------------------
    f_fit, f_cal, f_test = fit.feats(), cal.feats(), test.feats()
    ests = default_estimators(with_order)
    for e in ests:
        e.fit(f_fit, (~fit.local_ok).astype(int))
    scores = {e.name: (e.predict_error(f_cal), e.predict_error(f_test)) for e in ests}
    R["error_detection"] = {name: M.error_detection(s_test, ~lo) for name, (_, s_test) in scores.items()}
    R["coefficients"] = {e.name: e.coefficients() for e in ests if hasattr(e, "coefficients")}
    R["local_passes"] = {e.name: (2 if e.name == EXTENDED_E else 1) for e in ests}

    # ---- fixed-budget operating points (threshold chosen on calib) ---------
    R["budgets"] = {}
    o_rate, o_acc = M.oracle_curve(lo, co)
    for b in BUDGETS:
        row = {}
        for name, (s_cal, s_test) in scores.items():
            t = M.threshold_for_budget(s_cal, b)
            route = M.route_by_threshold(s_test, t)
            res = M.system_outcome(route, lo, co)
            res["threshold"] = t
            res["cost_per_1k"] = cloud_cost(test, route, priced_as) * per_1k
            rnd = M.random_accuracy(res["cloud_rate"], lo, co)
            orc = float(np.interp(res["cloud_rate"], o_rate, o_acc))
            res["random_accuracy_same_rate"] = float(rnd)
            res["oracle_accuracy_same_rate"] = orc
            res["oracle_gap_closed"] = float((res["accuracy"] - rnd) / (orc - rnd)) if orc > rnd else None
            if name != "D_maxprob":  # calibrated estimators can predict their own kept-set accuracy
                kept = route == M.LOCAL
                res["predicted_local_acc_kept"] = float(1 - s_test[kept].mean())
                res["realized_local_acc_kept"] = float(lo[kept].mean())
            row[name] = res
        R["budgets"][str(b)] = row

    # paired bootstrap: headline E vs D (and vs random draw) at each budget
    R["bootstrap"] = {}
    rng = np.random.default_rng(0)
    for b in BUDGETS:
        def correct_for(name):
            t = M.threshold_for_budget(scores[name][0], b)
            route = M.route_by_threshold(scores[name][1], t)
            return np.where(route == M.LOCAL, lo, co)
        rand_route = rng.random(n) < b
        rand_correct = np.where(rand_route, co, lo)
        entry = {f"{HEADLINE_E}_vs_D": M.paired_bootstrap(correct_for(HEADLINE_E), correct_for("D_maxprob")),
                 f"D_vs_random": M.paired_bootstrap(correct_for("D_maxprob"), rand_correct)}
        if with_order:
            entry[f"{EXTENDED_E}_vs_{HEADLINE_E}"] = M.paired_bootstrap(correct_for(EXTENDED_E), correct_for(HEADLINE_E))
        R["bootstrap"][str(b)] = entry

    # ---- target mode: cheapest threshold whose calib accuracy is within TARGET_GAP of always-cloud
    target = R["baselines"]["calib_cloud_accuracy"] - TARGET_GAP
    target_routes = {}
    R["target_mode"] = {"target_calib_accuracy": target, "methods": {}}
    for name, (s_cal, s_test) in scores.items():
        c_rate, c_acc = M.cascade_curve(s_cal, cal.local_ok, cal.cloud_ok)
        ok = np.nonzero(c_acc >= target)[0]
        k = int(ok[0]) if len(ok) else len(s_cal)
        t = M.threshold_for_budget(s_cal, k / len(s_cal))
        route = M.route_by_threshold(s_test, t)
        res = M.system_outcome(route, lo, co)
        target_routes[name] = route
        res["calib_cloud_rate"] = k / len(s_cal)
        res["cost_per_1k"] = cloud_cost(test, route, priced_as) * per_1k
        res["cost_saving_vs_always_cloud"] = 1 - res["cost_per_1k"] / (always_cloud_cost * per_1k)
        R["target_mode"]["methods"][name] = res

    # ---- full curves (reporting only) ------------------------------------
    curves = {"rate": o_rate, "oracle": o_acc, "random": M.random_accuracy(o_rate, lo, co)}
    R["area_vs_oracle"] = {}
    for name, (_, s_test) in scores.items():
        _, acc = M.cascade_curve(s_test, lo, co)
        curves[name] = acc
        R["area_vs_oracle"][name] = M.normalized_area(o_rate, acc, lo, co)
    pd.DataFrame(curves).to_csv(out_dir / "curves.csv", index=False)

    # reliability data for the plot
    rel = []
    for name, (_, s_test) in scores.items():
        order = np.argsort(s_test)
        for b in np.array_split(order, 10):
            rel.append({"method": name, "pred": float(s_test[b].mean()), "actual": float((~lo[b]).mean()), "n": len(b)})
    pd.DataFrame(rel).to_csv(out_dir / "reliability.csv", index=False)

    # ---- latency ---------------------------------------------------------
    R["local_latency_ms"] = {
        "one_pass_p50": float(np.median(test.local_ms)), "one_pass_p95": float(np.quantile(test.local_ms, 0.95)),
        "two_pass_p50": float(np.median(test.local_ms + test.local_rev_ms)) if with_order else None,
    }

    # ---- privacy stress test ---------------------------------------------
    best = EXTENDED_E if with_order else HEADLINE_E
    R["privacy"] = privacy_scenarios(model, cloud, ests, best, scores[best][0], priced_as)

    # ---- success criteria, at the target-mode operating points ------------
    leaks = R["privacy"]["routers"]["deny_then_abstain"]["pii_requests_sent_to_cloud_unredacted"]
    R["criteria"] = evaluate_criteria(test, target_routes, R["local_passes"],
                                      {k: v[1] for k, v in scores.items()}, priced_as, leaks)

    # ---- save router artifact used by the API -----------------------------
    with open(out_dir / "router.pkl", "wb") as f:
        pickle.dump({"estimator": next(e for e in ests if e.name == best), "estimator_name": best,
                     "threshold": M.threshold_for_budget(scores[best][0], 0.2), "budget": 0.2,
                     "model": model, "uses_reverse_pass": best == EXTENDED_E}, f)

    (out_dir / "metrics.json").write_text(json.dumps(R, indent=2, ensure_ascii=False, default=float))
    from .report import write_report
    from .simulator import write_simulator

    write_report(R, out_dir)
    write_simulator(R, out_dir)
    print(f"wrote {out_dir}/metrics.json and REPORT.md")
    return R


def privacy_scenarios(model, cloud, ests, best, s_cal_best, priced_as, budget=0.2) -> dict:
    """Same router (threshold from calib, budget 20%), test split where 20% of rows carry synthetic PII."""
    df = load_eval_split("test_pii")
    policy = PrivacyPolicy()
    decisions = [policy.decide(t) for t in df["text"]]
    has_pii = np.array([d.permission != CloudPermission.ALLOW for d in decisions])
    injected = df["pii_injected"].notna().to_numpy()
    redacted_ids = [text_id(redact(t)) if h else i for t, h, i in zip(df["text"], has_pii, df["id"])]

    raw = load_frame("test_pii", model, cloud, df=df)
    red = load_frame("test_pii", model, cloud, df=df, cloud_ids=redacted_ids)
    est = next(e for e in ests if e.name == best)
    s = est.predict_error(raw.feats())
    t = M.threshold_for_budget(s_cal_best, budget)
    lo = raw.local_ok
    n = len(lo)

    out = {"n": n, "rows_with_injected_pii": int(injected.sum()),
           "detector_recall": float(has_pii[injected].mean()),
           "detector_false_positive_rate": float(has_pii[~injected].mean()),
           "estimator": best, "budget": budget, "routers": {}}

    def add(name, route, cloud_ok, in_tok, out_tok, leaks):
        r = M.system_outcome(route, lo, cloud_ok)
        r["pii_requests_sent_to_cloud_unredacted"] = int(leaks)
        r["cost_per_1k"] = cloud_cost(raw, route, priced_as, in_tok, out_tok) * 1000 / n
        out["routers"][name] = r

    naive = M.route_by_threshold(s, t)
    add("no_policy", naive, raw.cloud_ok, raw.cloud_in, raw.cloud_out, ((naive == M.CLOUD) & has_pii).sum())
    deny = M.route_by_threshold(s, t, cloud_allowed=~has_pii, on_deny="abstain")
    add("deny_then_abstain", deny, raw.cloud_ok, raw.cloud_in, raw.cloud_out, ((deny == M.CLOUD) & (has_pii | injected)).sum())
    keep = M.route_by_threshold(s, t, cloud_allowed=~has_pii, on_deny="local")
    add("deny_then_local", keep, raw.cloud_ok, raw.cloud_in, raw.cloud_out, ((keep == M.CLOUD) & (has_pii | injected)).sum())
    redr = M.route_by_threshold(s, t)
    add("redact_then_cloud", redr, red.cloud_ok, red.cloud_in, red.cloud_out, 0)
    always = np.full(n, M.CLOUD)
    add("B_always_cloud_no_policy", always, raw.cloud_ok, raw.cloud_in, raw.cloud_out, has_pii.sum())
    return out
