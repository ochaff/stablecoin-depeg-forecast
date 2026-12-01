"""Early-warning value summary for the paper: WA-NBC (expected-loss weights), V(0.10) and the break-even ratio r*.

    python slides/compute_value_summary.py              # -> slides/data/value_summary.{csv,tex} (event-state mask)
    python slides/compute_value_summary.py --unmasked   # -> slides/data/value_summary_unmasked.{csv,tex}

Reads the tallies of compute_calibrated.py (calibrated_policy_grid.csv) and the weights of
compute_simple_cost_loss_prior.py (simple_cost_loss_weights.csv). Same rule as the notebook: a user with
cost-loss ratio r acts when the score (raw for forecasters, Platt-calibrated for classifiers) reaches r, and
V(r) = (D - r A) / (N (1 - r)), on the 2024 CV test blocks (counts pooled over folds) and on the holdout.
Curves are computed per run and averaged across runs.

  WA-NBC   sum_k w_k V(r_k), w = expected-loss weights ("simple: expected loss") and, for the sensitivity,
           the same weights without the March 2023 USDC event ("simple: excl. USDC 2023-03")
  V(0.10)  value at r = 0.10
  share+   share of users with positive value: sum_k w_k 1{V(r_k) > 0}, expected-loss weights
  r*       break-even ratio: largest r such that V > 0 at every grid ratio up to r (NaN if V(0.01) <= 0).
           Only meaningful for curves that are positive from the bottom of the grid (SCQF); reported in the text.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
R = np.round(np.arange(0.01, 0.501, 0.01), 4)
NAMES = {"ANGEL exceedance": "SCQF", "GARCH-t": "GARCH-$t$", "TiDE forecast": "TiDE", "TimeXer forecast": "TimeXer",
         "ARIMA": "ARIMA", "Kumo": "Kumo", "TabICL": "TabICL", "CatBoost": "CatBoost", "XGBoost": "XGBoost",
         "LightGBM": "LightGBM", "Random forest": "Random forest"}
PRIORS = {"wanbc": "simple: expected loss", "wanbc_excl": "simple: excl. USDC 2023-03"}
SUFFIX = "_unmasked" if "--unmasked" in sys.argv else ""


def curves():
    g = pd.read_csv(DATA / f"calibrated_policy_grid{SUFFIX}.csv")
    g["p"] = g.p.round(4)
    fam = g.drop_duplicates("model").set_index("model").family
    out = {}
    for (period, model), d in g[g.split.eq("test")].groupby(["period", "model"]):
        if model not in NAMES:
            continue
        cal = "calibrated" if fam[model] == "classifier" else "raw"
        d = d[d.calibration.eq(cal)].groupby(["run", "p"])[["D", "N", "A"]].sum().reset_index()
        runs = []
        for _, gr in d.groupby("run"):
            gr = gr.set_index("p").reindex(R)
            if not gr.D.isna().any():
                runs.append(((gr.D - R * gr.A) / (gr.N * (1 - R))).to_numpy())
        if runs:
            out[(period, model)] = (np.mean(runs, axis=0), len(runs))
    return out


def main():
    w = pd.read_csv(DATA / "simple_cost_loss_weights.csv", index_col=0)
    rows = []
    for (period, model), (v, n) in curves().items():
        pos = v > 0
        k = len(pos) if pos.all() else int(np.argmin(pos))
        we = w[PRIORS["wanbc"]].to_numpy() / w[PRIORS["wanbc"]].sum()
        rows.append(dict(period=period, model=NAMES[model], runs=n,
                         **{k_: float(v @ (w[c].to_numpy() / w[c].sum())) for k_, c in PRIORS.items()},
                         v010=float(v[np.isclose(R, 0.10)][0]), share_pos=float(we[pos].sum()),
                         r_star=float(R[k - 1]) if k > 0 else np.nan))
    t = pd.DataFrame(rows)
    order = list(NAMES.values())
    t["model"] = pd.Categorical(t.model, order, ordered=True)
    t = t.sort_values(["model", "period"])
    t.to_csv(DATA / f"value_summary{SUFFIX}.csv", index=False)

    wide = t.pivot(index="model", columns="period", values=["wanbc", "v010", "share_pos"]).reindex(order)
    f = lambda x, d=3: "--" if pd.isna(x) else (f"{abs(x):.{d}f}" if round(x, d) >= 0 else f"$-{abs(x):.{d}f}$")
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{2024 cross-validation} & \multicolumn{3}{c}{Holdout} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Model & WA-NBC & $V(0.10)$ & $\pi^{+}$ & WA-NBC & $V(0.10)$ & $\pi^{+}$ \\", r"\midrule"]
    for m in order:
        cells = []
        for p in ("CV", "holdout"):
            cells += [f(wide.loc[m, ("wanbc", p)]), f(wide.loc[m, ("v010", p)]), f(wide.loc[m, ("share_pos", p)], 2)]
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
        if m == "ARIMA":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (DATA / f"value_summary{SUFFIX}.tex").write_text("\n".join(lines) + "\n")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
