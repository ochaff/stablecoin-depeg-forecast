"""Gegenbauer-alpha sensitivity of SCQF on the 2024 CV: alpha = 0.1 (paper) against each other alpha run, per outer fold.

    .venv/bin/python slides/compute_alpha_sensitivity.py
    -> slides/data/alpha_sensitivity/{per_run,per_fold,summary}.csv  (read by slides/alpha_sensitivity.ipynb)

Runs (scripts/run_alpha_sensitivity.sh, ALPHAS="1" on 2026-12-09, "0.5 2" added later): the paper's SCQF CV refit
(reference hyper-parameters, seeds 1233 / 7 / 42) on the full dataset built with each alpha (alpha = 0.5 is the
unweighted, OLS fit); every alpha found in lightning_logs/earlywarning_alpha_sens_2026-12-09 is compared with 0.1; only the 57 liquidity-shape columns differ. alpha = 0.1 runs are those of
lightning_logs/earlywarning_threshold_sens_2026-12-09 (same code and seeds; their pooled WA-NBC is the paper's 0.452
within 0.002).

Per run and outer fold (test block of the fold):
  forecast        CRPS, twCRPS, mean quantile loss over the grid and at 1 % / 99 % (fold_metrics.csv: fc_test_*),
                  24 h-ahead windows, lower is better
  early warning   WA-NBC of 'alert when P >= r' on the fold's 15 bp onsets (paper rule: raw exceedance probability,
                  event-state mask, simple cost-loss prior of slides/data/simple_cost_loss_weights.csv), AUC and
                  AUPRC of the 2-24 h onset target; higher is better
Pooled CV: WA-NBC from the tallies summed over folds (as in tab:wanbc); forecast scores weighted by test windows.
Seeds are matched across alpha (same seed, same folds), so each seed gives one paired comparison per fold.
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "slides")]
import compute_results as CR  # noqa: E402
from early_warning.events import event_onsets, score_events  # noqa: E402

OUT = REPO / "slides/data/alpha_sensitivity"
BASE, OTHER = (REPO / "lightning_logs/earlywarning_threshold_sens_2026-12-09",
               REPO / "lightning_logs/earlywarning_alpha_sens_2026-12-09")
ALPHAS = sorted({0.1} | {float(d.name.rsplit("_", 1)[1]) for d in OTHER.glob("fc_full_seed*_ANGEL_fc_exceedance_alpha_*")})
SEEDS = (1233, 7, 42)
THRESHOLD, MASK_HOURS = 15, 24
P_GRID = np.round(np.arange(0.01, 0.501, 0.01), 4)
FC = {"fc_test_crps": "CRPS", "fc_test_twcrps": "twCRPS", "fc_test_ql_grid": "QL (grid mean)",
      "fc_test_ql_0.01": "QL 1%", "fc_test_ql_0.99": "QL 99%"}
EW = {"wanbc": "WA-NBC", "fold_auc": "AUC", "fold_auprc": "AUPRC"}
LOWER_BETTER = set(FC.values())
G = {}


def run_dir(alpha, seed):
    return (BASE if alpha == 0.1 else OTHER) / f"fc_full_seed{seed}_ANGEL_fc_exceedance_alpha_{alpha:g}"


def init():
    ew, context, ctx_cv, _ = CR.setup()
    G.update(ew=ew, context=context, ctx_cv=ctx_cv, absd=context.set_index("timestamp").depeg_bps.abs(),
             events=event_onsets(context, THRESHOLD, ew.depeg_event_reset_hours))


def fold_tallies(job):
    """Tallies of the paper's rule per fold of one run (raw exceedance probability, event-state mask)."""
    alpha, seed = job
    s = pd.read_parquet(run_dir(alpha, seed) / "artifacts/cv/operational_scores.parquet")
    s["timestamp"] = pd.to_datetime(s.timestamp, utc=True)
    held = G["absd"].ge(THRESHOLD).astype(float).rolling(f"{MASK_HOURS}h").max()
    rows = []
    for f, g in s[s.split.eq("test")].groupby("fold"):
        g = g.sort_values("timestamp").reset_index(drop=True)
        h = held.reindex(pd.DatetimeIndex(g.timestamp)).fillna(0).to_numpy() > 0
        pc = np.where(h, 0.0, g.probability.to_numpy(float))
        for p in P_GRID:
            m = score_events(g, pc, p, G["events"], CR.MIN_LEAD, CR.MAX_LEAD, CR.COOLDOWN, outcome_context=G["ctx_cv"])
            rows.append(dict(alpha=alpha, seed=seed, fold=f, p=p, D=m["detected"], N=m["events"],
                             A=m["timely_alert_episodes"] + m["false_alerts"], test_hours=len(g)))
    return pd.DataFrame(rows)


def wanbc(t, w):
    t = t.set_index("p").reindex(P_GRID)
    return float(((t.D - P_GRID * t.A) / (t.N * (1 - P_GRID))).to_numpy() @ w)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(a, s) for a in ALPHAS for s in SEEDS
            if (run_dir(a, s) / "artifacts/cv/operational_scores.parquet").exists()]
    missing = [(a, s) for a in ALPHAS for s in SEEDS if (a, s) not in jobs]
    if missing:
        print("not run yet (skipped):", missing)
    init()
    with Pool(min(len(jobs), 8), initializer=init) as p:
        tal = pd.concat(p.map(fold_tallies, jobs), ignore_index=True)
    W = pd.read_csv(REPO / "slides/data/simple_cost_loss_weights.csv", index_col=0)["simple: expected loss"]
    w = W.to_numpy() / W.sum()

    rows = []
    for (a, s), g in tal.groupby(["alpha", "seed"]):
        fm = pd.read_csv(run_dir(a, s) / "artifacts/cv/fold_metrics.csv").set_index("fold")
        for f, gf in g.groupby("fold"):
            r = dict(alpha=a, seed=s, fold=str(f), events=int(gf.N.iloc[0]), test_hours=int(gf.test_hours.iloc[0]),
                     wanbc=wanbc(gf, w), **{k: fm.loc[f, k] for k in (*FC, "fold_auc", "fold_auprc")})
            rows.append(r)
        pooled = g.groupby("p", as_index=False)[["D", "N", "A"]].sum()
        wt = g.drop_duplicates("fold").set_index("fold").test_hours
        rows.append(dict(alpha=a, seed=s, fold="pooled", events=int(pooled.N.iloc[0]), test_hours=int(wt.sum()),
                         wanbc=wanbc(pooled, w),
                         **{k: float(np.average(fm.loc[wt.index, k], weights=wt)) for k in FC},
                         fold_auc=np.nan, fold_auprc=np.nan))
    per_run = pd.DataFrame(rows).rename(columns={**FC, **EW})
    per_run.to_csv(OUT / "per_run.csv", index=False)

    # per fold and alpha != 0.1: mean over seeds, paired difference to 0.1, how many seeds favour alpha = 0.1
    metrics = list(FC.values()) + list(EW.values())
    out = []
    for fold in per_run.fold.unique():
        for metric in metrics:
            d = per_run[per_run.fold.eq(fold)].pivot(index="seed", columns="alpha", values=metric)
            for a in [x for x in d.columns if x != 0.1]:
                dd = d[[0.1, a]].dropna()
                if dd.empty:
                    continue
                diff = dd[0.1] - dd[a]
                better01 = (diff < 0) if metric in LOWER_BETTER else (diff > 0)
                out.append(dict(fold=fold, metric=metric, alpha=a, direction="lower" if metric in LOWER_BETTER else "higher",
                                alpha_0p1=dd[0.1].mean(), alpha_other=dd[a].mean(), diff=diff.mean(),
                                rel_diff=diff.mean() / abs(dd[a].mean()), seeds=len(dd),
                                seeds_0p1_better=int(better01.sum()),
                                winner="0.1" if (diff.mean() < 0) == (metric in LOWER_BETTER) else f"{a:g}"))
    per_fold = pd.DataFrame(out)
    pd.set_option("display.width", 220)
    if per_fold.empty:
        print("only alpha = 0.1 available")
        return
    per_fold.to_csv(OUT / "per_fold.csv", index=False)

    # summary per alpha: folds won by alpha = 0.1 (by seed mean) and paired seed-fold comparisons won
    f4 = per_fold[per_fold.fold.ne("pooled")]
    summ = f4.groupby(["alpha", "metric"], sort=False).agg(
        folds=("fold", "size"), folds_0p1_wins=("winner", lambda x: (x == "0.1").sum()),
        pairs=("seeds", "sum"), pairs_0p1_wins=("seeds_0p1_better", "sum"))
    pooled = per_fold[per_fold.fold.eq("pooled")].set_index(["alpha", "metric"])[
        ["alpha_0p1", "alpha_other", "seeds_0p1_better"]]
    summ = summ.join(pooled.rename(columns={"alpha_0p1": "pooled_0p1", "alpha_other": "pooled_other",
                                            "seeds_0p1_better": "pooled_seeds_0p1_wins"}))
    summ.to_csv(OUT / "summary.csv")
    print(per_run[per_run.fold.eq("pooled")].groupby("alpha")[metrics].mean().round(4).to_string())
    print(summ.round(4).to_string())

if __name__ == "__main__":
    main()
