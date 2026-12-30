"""Write results/simulator.html: a self-contained page with user-set prices and the measured accuracy curve."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TEMPLATE = Path(__file__).with_name("simulator.html")
SHORT = {"claude-haiku-5-5": "Haiku 5.5", "claude-sonnet-5-6": "Sonnet 5.6", "claude-opus-5-6": "Opus 5.6"}


def simulator_data(R: dict, curves: pd.DataFrame) -> dict:
    grid = np.linspace(0, 1, 101)
    at = lambda col: np.interp(grid, curves["rate"], curves[col]).round(4).tolist()
    ps = R["criteria"]["price_sensitivity"]
    energy = ps["electricity_per_request"]
    return {"n": R["sizes"]["test"], "eplus": at(ps["method"]), "d": at("D_maxprob"), "rand": at("random"),
            "cloud": R["baselines"]["B_always_cloud"]["accuracy"],
            "presets": [{"name": f"{SHORT.get(m, m)} fiyatı + elektrik", "local": float(f"{energy:.3g}"),
                         "cloud": float(f"{p['always_cloud_per_1k'] / 1000:.3g}")} for m, p in ps["models"].items()]}


def write_simulator(R: dict, out_dir: Path) -> None:
    data = simulator_data(R, pd.read_csv(out_dir / "curves.csv"))
    html = TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
    (out_dir / "simulator.html").write_text(html)
