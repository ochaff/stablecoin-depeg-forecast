"""Paper figure: decision curves V(r) of the early warnings, 2024 CV and holdout, with the cost-loss weights.

    python slides/figure_decision_curves.py   # -> slides/figures/paper/warning_decision_curves.{png,pdf}

Reads slides/data/paper/value_curves_summary.csv (compute_value_curves.py; mean / min / max over runs of the
decision rule 'act when P >= r', headline probability: raw for forecasters, Platt for classifiers) and the
expected-loss weights of slides/data/simple_cost_loss_weights.csv.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

S = Path(__file__).resolve().parent
OUT = S / "figures/paper"

# model -> (label, color, linestyle, linewidth); palette slots 1-3 (all-pairs safe) + neutral dashed baseline
SERIES = {
    "SCQF": ("SCQF", "#2a78d6", "-", 2.0),
    "TimeXer": ("TimeXer", "#eb6834", "-", 1.4),
    "Kumo": ("Kumo", "#1baf7a", "-", 1.4),
    "GARCH-t": ("GARCH-$t$", "#7a7974", (0, (4, 2)), 1.4),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(S / "data/paper/value_curves_summary.csv")
    s = s[s.rule.eq("decision")]
    w = pd.read_csv(S / "data/simple_cost_loss_weights.csv", index_col=0)["simple: expected loss"]
    w = w / w.sum()

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[3.2, 1], hspace=0.08, wspace=0.14))
    for j, (period, title) in enumerate((("CV", "2024 cross-validation"), ("holdout", "Holdout"))):
        ax = axes[0, j]
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
        for model, (lab, col, ls, lw) in SERIES.items():
            d = s[s.period.eq(period) & s.model.eq(model)].sort_values("r")
            if d.empty:
                continue
            if d.runs.iloc[0] > 1:
                ax.fill_between(d.r, d.V_min, d.V_max, color=col, alpha=0.14, lw=0, zorder=2)
            ax.plot(d.r, d.V, color=col, ls=ls, lw=lw, label=lab, zorder=4 if model == "SCQF" else 3,
                    solid_capstyle="round")
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.set_ylim(-1.0, 1.0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if j == 0:
            ax.set_ylabel("Value $V(r)$")
        else:
            ax.tick_params(labelleft=False)

        wx = axes[1, j]
        wx.bar(w.index, w.to_numpy(), width=0.008, color="#9b9a94", lw=0)
        wx.set_xlim(0, 0.51)
        wx.set_xlabel("Cost--loss ratio $r$".replace("--", "–"))
        for sp in ("top", "right"):
            wx.spines[sp].set_visible(False)
        wx.grid(axis="y", color=GRID, lw=0.6)
        wx.set_axisbelow(True)
        if j == 0:
            wx.set_ylabel("Weight")
        else:
            wx.tick_params(labelleft=False)
        wx.set_ylim(0, w.max() * 1.15)

    axes[0, 0].legend(loc="lower left", frameon=False, ncol=2, fontsize=8.5, handlelength=2.2)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"warning_decision_curves.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print(OUT / "warning_decision_curves.png")


if __name__ == "__main__":
    main()
