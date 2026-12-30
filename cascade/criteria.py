"""Check the project's success criteria, with local compute priced in.

Targets come from the project brief. Each criterion is judged with a paired
bootstrap over test requests:
  pass          the target is met and the 95% interval stays on the right side
  inconclusive  the interval contains the target
  fail          the target is missed and the interval stays on the wrong side
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import f1_score

from . import metrics as M
from .cloud import PRICES
from .config import N_LABELS

MAX_QUALITY_LOSS = 0.02
MIN_CLOUD_REDUCTION = 0.30
MIN_COST_SAVING = 0.20


@dataclass(frozen=True)
class LocalCost:
    """Assumptions, not measurements. Only the request latencies they multiply are measured."""

    watts: float = 20.0            # laptop power draw while the model runs
    usd_per_kwh: float = 0.15
    hardware_usd: float = 600.0    # a machine bought only to run the local tier
    amortization_months: int = 36

    def energy_usd(self, latency_ms):
        return np.asarray(latency_ms) / 3.6e6 * self.watts / 1000 * self.usd_per_kwh

    @property
    def hardware_usd_per_month(self) -> float:
        return self.hardware_usd / self.amortization_months


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, labels=range(N_LABELS), average="macro", zero_division=0))


def judge(value: float, lo: float, hi: float, target: float, strict: bool = False) -> str:
    """Higher is better for `value`. strict: the target itself does not count as met."""
    if lo > target or (lo == target and not strict):
        return "pass"
    if hi < target or (hi == target and strict):
        return "fail"
    return "inconclusive"


def token_cost(in_tok, out_tok, priced_as: str):
    p_in, p_out = PRICES[priced_as]
    return (np.asarray(in_tok) * p_in + np.asarray(out_tok) * p_out) / 1e6


def operating_points(fr, routes: dict, passes: dict, priced_as: str, local: LocalCost) -> dict:
    """Per-request predictions, cost and latency for A, B and every routed method."""
    api = token_cost(fr.cloud_in, fr.cloud_out, priced_as)
    n = len(fr.y)
    out = {
        "A_always_local": {"route": np.full(n, M.LOCAL), "pred": fr.local_pred,
                           "cost": local.energy_usd(fr.local_ms), "ms": fr.local_ms},
        "B_always_cloud": {"route": np.full(n, M.CLOUD), "pred": fr.cloud_pred, "cost": api, "ms": fr.cloud_ms},
    }
    for name, route in routes.items():
        sent = route == M.CLOUD
        ms = fr.local_ms + (fr.local_rev_ms if passes[name] == 2 else 0)
        out[name] = {"route": route, "pred": np.where(sent, fr.cloud_pred, fr.local_pred),
                     "cost": local.energy_usd(ms) + sent * api, "ms": ms + sent * fr.cloud_ms}
    return out


def summarize(y, op) -> dict:
    return {"accuracy": float((op["pred"] == y).mean()), "macro_f1": macro_f1(y, op["pred"]),
            "cloud_rate": float((op["route"] == M.CLOUD).mean()), "cost_per_1k": float(op["cost"].mean() * 1000),
            "p50_ms": float(np.median(op["ms"])), "p95_ms": float(np.quantile(op["ms"], 0.95))}


def check(y, op, ref, p_err, p_raw, leaks: int, n_boot: int = 1000, seed: int = 0) -> dict:
    """op vs always-cloud `ref`; p_err vs the raw confidence `p_raw` for the calibration criteria."""
    wrong = p_err["wrong"].astype(float)
    e, r = p_err["score"], p_raw
    acc = (op["pred"] == y).astype(float) - (ref["pred"] == y)
    sent = op["route"] == M.CLOUD
    stats = {
        "accuracy_vs_cloud": (lambda i: acc[i].mean(), -MAX_QUALITY_LOSS, False),
        "macro_f1_vs_cloud": (lambda i: macro_f1(y[i], op["pred"][i]) - macro_f1(y[i], ref["pred"][i]),
                              -MAX_QUALITY_LOSS, False),
        "cloud_call_reduction": (lambda i: 1 - sent[i].mean(), MIN_CLOUD_REDUCTION, False),
        "ece_improvement": (lambda i: M.ece(r[i], wrong[i]) - M.ece(e[i], wrong[i]), 0.0, True),
        "brier_improvement": (lambda i: ((r[i] - wrong[i]) ** 2 - (e[i] - wrong[i]) ** 2).mean(), 0.0, True),
        "cost_saving": (lambda i: 1 - op["cost"][i].sum() / ref["cost"][i].sum(), MIN_COST_SAVING, False),
    }
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = [rng.integers(0, n, n) for _ in range(n_boot)]
    out = {}
    for name, (fn, target, strict) in stats.items():
        value = float(fn(np.arange(n)))
        lo, hi = np.quantile([fn(i) for i in draws], [0.025, 0.975])
        out[name] = {"value": value, "ci_low": float(lo), "ci_high": float(hi), "target": target,
                     "verdict": judge(value, lo, hi, target, strict)}
    out["privacy_leaks"] = {"value": leaks, "target": 0, "verdict": "pass" if leaks == 0 else "fail"}
    return out


def price_sensitivity(fr, op, ref_ms_mean: float, local: LocalCost,
                      prices=("claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5")) -> dict:
    """Same routing, other price lists. Volume at which a dedicated machine pays for itself.

    `capacity_per_month` is what one machine can serve back to back at the measured mean latency.
    """
    sent = op["route"] == M.CLOUD
    energy = (op["cost"] - sent * token_cost(fr.cloud_in, fr.cloud_out, op["priced_as"])).mean()
    capacity = 30 * 24 * 3.6e6 / ref_ms_mean
    rows = {}
    for model in prices:
        api = token_cost(fr.cloud_in, fr.cloud_out, model)
        full, cascade = api.mean(), energy + (sent * api).mean()
        saved = full - cascade
        volume = local.hardware_usd_per_month / saved if saved > 0 else None
        rows[model] = {"always_cloud_per_1k": float(full * 1000), "cascade_per_1k": float(cascade * 1000),
                       "saving": float(saved / full),
                       "max_local_cost_per_1k_for_target": float((full * (1 - MIN_COST_SAVING) - (sent * api).mean()) * 1000),
                       "breakeven_requests_per_month": None if volume is None else float(volume),
                       "pays_off_within_capacity": volume is not None and volume <= capacity}
    return {"capacity_per_month": float(capacity), "electricity_per_request": float(energy), "models": rows}


def evaluate_criteria(fr, routes, passes, scores_test, priced_as, leaks, local: LocalCost | None = None,
                      n_boot: int = 1000) -> dict:
    local = local or LocalCost()
    ops = operating_points(fr, routes, passes, priced_as, local)
    ref = ops["B_always_cloud"]
    wrong = ~fr.local_ok
    res = {"assumptions": asdict(local), "operating_points": {k: summarize(fr.y, v) for k, v in ops.items()},
           "checks": {name: check(fr.y, ops[name], ref, {"score": scores_test[name], "wrong": wrong},
                                  scores_test["D_maxprob"], leaks, n_boot)
                      for name in routes if name not in ("D_maxprob", "E_isotonic")}}
    best = "E_logreg+order" if "E_logreg+order" in routes else "E_logreg"
    local_ms = fr.local_ms + (fr.local_rev_ms if passes[best] == 2 else 0)
    res["price_sensitivity"] = {"method": best, **price_sensitivity(
        fr, {**ops[best], "priced_as": priced_as}, float(local_ms.mean()), local)}
    return res
