import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cascade import metrics as M
from cascade import runner
from cascade.criteria import LocalCost, evaluate_criteria, judge, macro_f1


def frame(n=700):
    rng = np.random.default_rng(0)
    y = np.arange(n) % 7
    ok = rng.random(n) < 0.7
    return SimpleNamespace(
        y=y, local_pred=np.where(ok, y, (y + 1) % 7), local_ok=ok, cloud_pred=y.copy(),
        local_ms=np.full(n, 1000.0), local_rev_ms=np.full(n, 500.0), cloud_ms=np.full(n, 200.0),
        cloud_in=np.full(n, 300), cloud_out=np.ones(n))


def run(fr, local=None):
    n = len(fr.y)
    score = np.where(fr.local_ok, 0.1, 0.9)
    route = M.route_by_threshold(score, 0.5)
    raw = np.full(n, 0.5)
    return evaluate_criteria(fr, {"D_maxprob": route, "E_logreg": route, "E_logreg+order": route},
                             {"D_maxprob": 1, "E_logreg": 1, "E_logreg+order": 2},
                             {"D_maxprob": raw, "E_logreg": score, "E_logreg+order": score},
                             "claude-haiku-5-5", 0, local, n_boot=100), route


def test_judge_uses_the_interval():
    assert judge(0.5, 0.4, 0.6, 0.3) == "pass"
    assert judge(0.35, 0.2, 0.5, 0.3) == "inconclusive"
    assert judge(0.1, 0.0, 0.2, 0.3) == "fail"
    assert judge(0.0, 0.0, 0.0, 0.0, strict=True) == "fail"


def test_macro_f1_counts_unparsed_answers_as_wrong():
    y = np.arange(7)
    assert macro_f1(y, y) == 1 and macro_f1(y, np.full(7, -1)) == 0


def test_every_request_pays_local_and_only_escalated_ones_pay_cloud():
    fr = frame()
    res, route = run(fr)
    ops, c = res["operating_points"], LocalCost()
    api = (300 * 0.10 + 1 * 0.50) / 1e6
    expected = float(c.energy_usd(1500)) + (route == M.CLOUD).mean() * api
    assert ops["E_logreg+order"]["cost_per_1k"] == pytest.approx(1000 * expected)
    assert ops["E_logreg"]["cost_per_1k"] < ops["E_logreg+order"]["cost_per_1k"]
    assert ops["E_logreg+order"]["p50_ms"] == 1500 and ops["E_logreg+order"]["p95_ms"] == 1700


def test_expensive_local_compute_fails_the_cost_criterion():
    res, _ = run(frame(), LocalCost(watts=5000))
    assert res["checks"]["E_logreg"]["cost_saving"]["verdict"] == "fail"
    assert res["price_sensitivity"]["models"]["claude-haiku-5-5"]["breakeven_requests_per_month"] is None
    assert run(frame())[0]["checks"]["E_logreg"]["cost_saving"]["verdict"] == "pass"


def test_energy_units():
    # 1 kW for one hour is 1 kWh
    assert LocalCost(watts=1000, usd_per_kwh=0.2).energy_usd(3.6e6) == pytest.approx(0.2)


def test_transient_failures_are_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "CACHE_DIR", tmp_path)
    df = pd.DataFrame({"id": ["a", "b", "c"], "text": ["a", "b", "c"]})
    errors = {"a": None, "b": "APITimeoutError", "c": "refusal"}
    runner._run("t", df, lambda t: {"pred": None, "error": errors[t]}, "t")
    assert set(runner.read_cache("t")) == {"a", "c"}
    runner._run("t", df, lambda t: {"pred": 1, "error": None}, "t")
    assert runner.read_cache("t")["b"]["pred"] == 1


def test_repeated_failures_stop_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "CACHE_DIR", tmp_path)
    df = pd.DataFrame({"id": list("abcdefgh"), "text": list("abcdefgh")})
    calls = []
    with pytest.raises(RuntimeError, match="AuthenticationError"):
        runner._run("t", df, lambda t: calls.append(t) or {"error": "AuthenticationError"}, "t")
    assert len(calls) == runner.MAX_CONSECUTIVE_FAILURES


def test_simulator_page_embeds_measured_data(tmp_path):
    from cascade.simulator import write_simulator

    crit, _ = run(frame())
    R = {"sizes": {"test": 700}, "criteria": crit, "baselines": {"B_always_cloud": {"accuracy": 1.0}}}
    pd.DataFrame({k: [0.0, 1.0] for k in ("rate", "random", "D_maxprob", "E_logreg+order")}).to_csv(tmp_path / "curves.csv")
    write_simulator(R, tmp_path)
    html = (tmp_path / "simulator.html").read_text()
    assert "/*DATA*/" not in html
    data = json.loads(html.split("const D=")[1].split(";\n")[0])
    assert len(data["eplus"]) == 101 and len(data["presets"]) == 3
