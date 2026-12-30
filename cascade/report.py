"""Write results/REPORT.md and the two figures from metrics.json + curves/reliability CSVs."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# Categorical slots (validated: adjacent CVD dE >= 11.8 on white); references are neutral gray.
SERIES = {"D_maxprob": "#257de0", "E_isotonic": "#f47230", "E_logreg": "#00b894", "E_logreg+order": "#f2a600"}
LABEL = {"D_maxprob": "D  raw max-prob", "E_isotonic": "E  isotonic max-prob",
         "E_logreg": "E  logistic (1 pass)", "E_logreg+order": "E+ logistic + order check (2 passes)"}
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(REF)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_curves(out_dir: Path, R: dict, max_rate=0.5):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = pd.read_csv(out_dir / "curves.csv")
    c = c[c["rate"] <= max_rate + 1e-9]
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=160)
    _style(ax)
    ax.plot(c["rate"], c["oracle"] * 100, color=REF, lw=1.5, ls="--", label="Oracle (knows labels)")
    ax.plot(c["rate"], c["random"] * 100, color=REF, lw=1.5, ls=":", label="C  random routing")
    ends = []
    for name, col in SERIES.items():
        if name in c:
            # isotonic is a monotone map of max-prob: same ranking as D, so its
            # curve lies exactly on D's. Dash it so the blue line shows through.
            ls = (0, (4, 3)) if name == "E_isotonic" else "-"
            label = LABEL[name] + (" (= D ranking)" if name == "E_isotonic" else "")
            ax.plot(c["rate"], c[name] * 100, color=col, lw=2, ls=ls, label=label)
            ends.append((c[name].iloc[-1] * 100, name))
    b = R["baselines"]
    ax.axhline(b["B_always_cloud"]["accuracy"] * 100, color=TEXT2, lw=1, alpha=0.6)
    ax.text(0.005, b["B_always_cloud"]["accuracy"] * 100 + 0.15, "B  always cloud", color=TEXT2,
            fontsize=8, ha="left", va="bottom")
    ax.set_xlabel("Share of requests sent to the cloud model", color=TEXT, fontsize=10)
    ax.set_ylabel("System accuracy on test (%)", color=TEXT, fontsize=10)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlim(0, max_rate)
    ax.set_title("Accuracy vs. cloud usage (test, n=%d)" % R["sizes"]["test"], color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_vs_cloud_rate.png", bbox_inches="tight")
    plt.close(fig)


def plot_reliability(out_dir: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = pd.read_csv(out_dir / "reliability.csv")
    fig, ax = plt.subplots(figsize=(5.5, 5.2), dpi=160)
    _style(ax)
    ax.plot([0, 1], [0, 1], color=REF, lw=1.2, ls="--", label="perfect calibration")
    for name, col in SERIES.items():
        d = r[r["method"] == name]
        if len(d):
            ax.plot(d["pred"], d["actual"], color=col, lw=2, marker="o", ms=5,
                    markeredgecolor="white", markeredgewidth=1.5, label=LABEL[name])
    ax.set_xlabel("Predicted P(local answer is wrong)", color=TEXT, fontsize=10)
    ax.set_ylabel("Observed error rate", color=TEXT, fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Reliability of the error estimate (test, 10 equal-size bins)", color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out_dir / "reliability.png")
    plt.close(fig)


def pct(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}%"


CHECK_LABEL = {
    "accuracy_vs_cloud": ("Accuracy vs. always-cloud", "loss <= 2 pp", "pp"),
    "macro_f1_vs_cloud": ("Macro-F1 vs. always-cloud", "loss <= 2 pp", "pp"),
    "cloud_call_reduction": ("Cloud calls avoided", ">= 30%", "%"),
    "ece_improvement": ("ECE reduction vs. raw confidence", "> 0", ""),
    "brier_improvement": ("Brier reduction vs. raw confidence", "> 0", ""),
    "cost_saving": ("Cost saving incl. local electricity", ">= 20%", "%"),
}


def _val(x, unit):
    return f"{100 * x:+.1f} pp" if unit == "pp" else f"{100 * x:.1f}%" if unit == "%" else f"{x:+.4f}"


def criteria_section(c: dict) -> list[str]:
    a = c["assumptions"]
    L = ["\n## Success criteria (target-mode operating points, test)\n",
         "| Method | Accuracy | Macro-F1 | Cloud calls | Cost / 1k incl. electricity | p50 | p95 |",
         "|---|---|---|---|---|---|---|"]
    for k, v in c["operating_points"].items():
        L.append(f"| {k} | {pct(v['accuracy'])} | {pct(v['macro_f1'])} | {pct(v['cloud_rate'])} | "
                 f"${v['cost_per_1k']:.4f} | {v['p50_ms'] / 1000:.1f} s | {v['p95_ms'] / 1000:.1f} s |")
    names = list(c["checks"])
    L += ["\nCloud latency is the 9B stand-in on the same laptop, not an API.\n",
          "| Criterion | Target | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for key, (label, target, unit) in CHECK_LABEL.items():
        cells = []
        for n in names:
            r = c["checks"][n][key]
            cells.append(f"**{r['verdict']}** {_val(r['value'], unit)} [{_val(r['ci_low'], unit)}, {_val(r['ci_high'], unit)}]")
        L.append(f"| {label} | {target} | " + " | ".join(cells) + " |")
    L.append("| Identifiers sent to cloud (deny policy) | 0 | "
             + " | ".join(f"**{c['checks'][n]['privacy_leaks']['verdict']}** {c['checks'][n]['privacy_leaks']['value']}" for n in names) + " |")
    s = c["price_sensitivity"]
    L += [f"\n## Does local compute pay for itself? ({s['method']})\n",
          f"Assumed, not measured: {a['watts']:.0f} W while running, ${a['usd_per_kwh']}/kWh, a ${a['hardware_usd']:.0f} machine "
          f"written off over {a['amortization_months']} months. Same routing at every price; the accuracy of the pricier models was not measured. "
          f"One machine can serve about {s['capacity_per_month']:,.0f} requests a month at the measured latency.\n",
          "| Cloud price list | Always cloud / 1k | Cascade / 1k (electricity only) | Saving | Requests/month to repay the machine | Within its capacity? |",
          "|---|---|---|---|---|---|"]
    for m, v in s["models"].items():
        be = v["breakeven_requests_per_month"]
        L.append(f"| {m} | ${v['always_cloud_per_1k']:.4f} | ${v['cascade_per_1k']:.4f} | {pct(v['saving'])} | "
                 f"{'never' if be is None else f'{be:,.0f}'} | {'yes' if v['pays_off_within_capacity'] else 'no'} |")
    return L


def write_report(R: dict, out_dir: Path):
    plot_curves(out_dir, R)
    plot_reliability(out_dir)
    b = R["baselines"]
    L = [f"# Results\n", f"Local: `{R['model']}` · Cloud: `{R['cloud']}` · cost priced as `{R['cost_priced_as']}`  ",
         f"Splits: fit {R['sizes']['fit']} / calib {R['sizes']['calib']} / test {R['sizes']['test']}\n",
         "## Baselines (test)\n", "| Method | Accuracy | Cloud calls | Cost / 1k requests |", "|---|---|---|---|",
         f"| A always local | {pct(b['A_always_local']['accuracy'])} | 0% | $0 |",
         f"| B always cloud | {pct(b['B_always_cloud']['accuracy'])} | 100% | ${b['B_always_cloud']['cost_per_1k']:.4f} |",
         f"\nLocal accuracy with the option list reversed: {pct(b['order_reversed_local_accuracy'])}.  ",
         "Headroom on test: " + ", ".join(f"{k} {v}" for k, v in R["headroom"].items()) + "\n",
         "## Error detection (test)\n", "| Estimator | AUROC | ECE | Brier | mean predicted error | actual error |",
         "|---|---|---|---|---|---|"]
    for k, v in R["error_detection"].items():
        L.append(f"| {k} | {v['auroc']:.3f} | {v['ece']:.3f} | {v['brier']:.3f} | {pct(v['mean_pred_error'])} | {pct(v['actual_error'])} |")
    L += ["\n## Fixed cloud budgets (threshold chosen on calib, applied to test)\n",
          "| Budget | Method | Accuracy | Cloud rate | Random @ same rate | Oracle @ same rate | Gap closed | Cost / 1k |",
          "|---|---|---|---|---|---|---|---|"]
    for bud, rows in R["budgets"].items():
        for k, v in rows.items():
            g = "–" if v["oracle_gap_closed"] is None else f"{v['oracle_gap_closed']:.2f}"
            L.append(f"| {pct(float(bud), 0)} | {k} | {pct(v['accuracy'])} | {pct(v['cloud_rate'])} | "
                     f"{pct(v['random_accuracy_same_rate'])} | {pct(v['oracle_accuracy_same_rate'])} | {g} | ${v['cost_per_1k']:.4f} |")
    L += ["\n## Paired bootstrap (test, 2000 resamples, accuracy difference)\n",
          "| Budget | Comparison | Δ accuracy | 95% CI |", "|---|---|---|---|"]
    for bud, rows in R["bootstrap"].items():
        for k, v in rows.items():
            L.append(f"| {pct(float(bud), 0)} | {k} | {100 * v['diff']:+.1f} pp | [{100 * v['ci_low']:+.1f}, {100 * v['ci_high']:+.1f}] |")
    tm = R["target_mode"]
    L += [f"\n## Target mode: cheapest routing within 1 pp of always-cloud (target {pct(tm['target_calib_accuracy'])} on calib)\n",
          "| Method | Test accuracy | Test cloud rate | Cost saving vs always-cloud |", "|---|---|---|---|"]
    for k, v in tm["methods"].items():
        L.append(f"| {k} | {pct(v['accuracy'])} | {pct(v['cloud_rate'])} | {pct(v['cost_saving_vs_always_cloud'])} |")
    L += ["\n## Area under the accuracy curve (0–50% cloud), share of the oracle's gain over random\n",
          "| Method | Normalized area |", "|---|---|"]
    L += [f"| {k} | {v:.3f} |" for k, v in R["area_vs_oracle"].items()]
    p = R["privacy"]
    L += [f"\n## Privacy stress test ({p['rows_with_injected_pii']} of {p['n']} test rows carry synthetic PII; "
          f"estimator {p['estimator']}, budget {pct(p['budget'], 0)})\n",
          f"Detector recall on injected rows: {pct(p['detector_recall'])}; false-positive rate on clean rows: {pct(p['detector_false_positive_rate'])}.\n",
          "| Router | Accuracy | Coverage | Cloud rate | Abstain | PII sent to cloud unredacted |", "|---|---|---|---|---|---|"]
    for k, v in p["routers"].items():
        L.append(f"| {k} | {pct(v['accuracy'])} | {pct(v['coverage'])} | {pct(v['cloud_rate'])} | {pct(v['abstain_rate'])} | {v['pii_requests_sent_to_cloud_unredacted']} |")
    L += criteria_section(R["criteria"])
    lat = R["local_latency_ms"]
    L += [f"\nLocal latency on this Mac: one pass p50 {lat['one_pass_p50']:.0f} ms / p95 {lat['one_pass_p95']:.0f} ms"
          + (f"; two passes p50 {lat['two_pass_p50']:.0f} ms." if lat["two_pass_p50"] else "."),
          "\n![accuracy vs cloud rate](accuracy_vs_cloud_rate.png)\n", "![reliability](reliability.png)\n"]
    (out_dir / "REPORT.md").write_text("\n".join(L) + "\n")
