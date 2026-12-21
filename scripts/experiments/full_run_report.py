"""Aggregate runs/summaries/full_run.jsonl: mean +- 95% CI per mission x budget, win counts, plot."""

import json
from collections import defaultdict

import numpy as np

from rover_sim.data.runs import RUNS_DIR, dumps
from rover_sim.viz.plots import INK, INK2, OCHRE, PAPER, RULE, SAGE, _style

rows = [json.loads(line) for line in (RUNS_DIR / "summaries" / "full_run.jsonl").read_text().splitlines()]
g = defaultdict(list)
for r in rows:
    g[(r["mission"], r["budget"])].append(r)


def ci(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


out = {}
for (m, b), rs in sorted(g.items()):
    d = {"n": len(rs), "sims": rs[0]["budget_each"]}
    for k in (
        "a_gap",
        "b_gap",
        "a_true_mean",
        "b_true_mean",
        "a_success_rate",
        "b_success_rate",
        "a_mujoco_pass",
        "b_mujoco_pass",
    ):
        if k in rs[0]:
            d[k] = ci([r[k] for r in rs])
    d["b_better_calibrated"] = sum(r["b_gap"] < r["a_gap"] for r in rs)
    d["b_higher_true"] = sum(r["b_true_mean"] > r["a_true_mean"] + 0.002 for r in rs)
    diff = [r["b_true_mean"] - r["a_true_mean"] for r in rs]
    d["true_diff_b_minus_a"] = ci(diff)
    out[f"{m}/{b}"] = d
    print(
        f"{m:22s} {b} n={d['n']:2d} gapA {d['a_gap'][0]:.3f}±{d['a_gap'][1]:.3f} gapB {d['b_gap'][0]:.3f}±{d['b_gap'][1]:.3f} "
        f"B-A true {d['true_diff_b_minus_a'][0]:+.3f}±{d['true_diff_b_minus_a'][1]:.3f} calib {d['b_better_calibrated']}/{d['n']}"
    )
(RUNS_DIR / "summaries" / "full_run_report.json").write_text(dumps(out), encoding="utf-8")

import matplotlib.pyplot as plt  # noqa: E402

missions = sorted({m for m, _ in g})
fig, axes = plt.subplots(
    1, len(missions), figsize=(4.2 * len(missions), 3.8), facecolor=PAPER, sharey=True, squeeze=False
)
for ax, m in zip(axes[0], missions):
    ks = sorted([k for k in out if k.startswith(m + "/")], key=lambda k: out[k]["sims"])
    x = [out[k]["sims"] for k in ks]
    _style(ax, m.replace("_v1", "").replace("mars_", ""), "simulator budget", "winner optimism gap (pred - true)")
    for key, col, lab in (("a_gap", OCHRE, "A: trust surrogate"), ("b_gap", SAGE, "B: closed loop")):
        mu = np.array([out[k][key][0] for k in ks])
        e = np.array([out[k][key][1] for k in ks])
        ax.plot(x, mu, color=col, lw=1.8, marker="o", label=lab)
        ax.fill_between(x, mu - e, mu + e, color=col, alpha=0.18, lw=0)
    ax.axhline(0, color=RULE, lw=1)
axes[0][0].legend(fontsize=8, frameon=False, labelcolor=INK2)
fig.suptitle("Surrogate optimism of search winners vs budget (mean, 95% CI over seeds)", color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(RUNS_DIR / "summaries" / "full_run_gap_vs_budget.png", dpi=150, facecolor=PAPER)
