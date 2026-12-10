"""SCQF feature-set ablations on the 2024 CV: full, core features, no liquidity shape, price only, per outer fold.

    .venv/bin/python slides/compute_ablation_cv.py [--exp EXPERIMENT]
    -> slides/data/ablation_cv/{tallies,per_run,per_fold}.csv

--exp: experiment under lightning_logs/ (default earlywarning_ablations_cv_2026-12-09; the rerun with per-origin
loss paths for the calm / stressed split is earlywarning_ablations_cv_stress_2026-12-10).

Runs: scripts/run_ablations_cv.sh (experiment earlywarning_ablations_cv_2026-12-09; seeds 1011 1101 1001 1111 1000 1010,
the six of the holdout ablation tab:scqf_ablation; reference hyper-parameters, batch 200 for no liquidity shape and
price only as in the holdout ablation). Metrics as in compute_alpha_sensitivity.py: per fold CRPS, twCRPS, QL
(fc_test_*, 24 h windows) and the paper's early-warning rule at 15 bp (raw exceedance probability, event-state mask,
simple cost-loss prior) -> WA-NBC, AUC, AUPRC, plus recall and false alerts per month at r = 0.1.
Pooled CV: tallies summed over folds; forecast scores weighted by test windows. Seeds are matched across variants.
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "slides")]
import compute_results as CR  # noqa: E402
from early_warning.events import event_onsets, score_events  # noqa: E402

OUT = REPO / "slides/data/ablation_cv"
RUNS = REPO / "lightning_logs/earlywarning_ablations_cv_2026-12-09"   # set by --exp
VARIANTS = ("full", "core_features", "no_liq_shape", "price_only")
SEEDS = (1011, 1101, 1001, 1111, 1000, 1010)
THRESHOLD, MASK_HOURS, R_OP = 15, 24, 0.1
P_GRID = np.round(np.arange(0.01, 0.501, 0.01), 4)
FC = {"fc_test_crps": "CRPS", "fc_test_twcrps": "twCRPS", "fc_test_ql_grid": "QL (grid mean)",
      "fc_test_ql_0.01": "QL 1%", "fc_test_ql_0.99": "QL 99%"}
EW = {"wanbc": "WA-NBC", "fold_auc": "AUC", "fold_auprc": "AUPRC"}
LOWER_BETTER = set(FC.values()) | {"FA/mo"}
HOURS_PER_MONTH = 24 * 365.25 / 12
G = {}


def run_dir(v, seed):
    return RUNS / f"fc_{v}_seed{seed}_ANGEL_fc_exceedance_alpha_0.1"


def init():
    ew, context, ctx_cv, _ = CR.setup()
    G.update(ew=ew, context=context, ctx_cv=ctx_cv, absd=context.set_index("timestamp").depeg_bps.abs(),
             events=event_onsets(context, THRESHOLD, ew.depeg_event_reset_hours))


def fold_tallies(job):
    v, seed = job
    s = pd.read_parquet(run_dir(v, seed) / "artifacts/cv/operational_scores.parquet")
    s["timestamp"] = pd.to_datetime(s.timestamp, utc=True)
    held = G["absd"].ge(THRESHOLD).astype(float).rolling(f"{MASK_HOURS}h").max()
    rows = []
    for f, g in s[s.split.eq("test")].groupby("fold"):
        g = g.sort_values("timestamp").reset_index(drop=True)
        h = held.reindex(pd.DatetimeIndex(g.timestamp)).fillna(0).to_numpy() > 0
        pc = np.where(h, 0.0, g.probability.to_numpy(float))
        for p in P_GRID:
            m = score_events(g, pc, p, G["events"], CR.MIN_LEAD, CR.MAX_LEAD, CR.COOLDOWN, outcome_context=G["ctx_cv"])
            rows.append(dict(variant=v, seed=seed, fold=f, p=p, D=m["detected"], N=m["events"], FA=m["false_alerts"],
                             A=m["timely_alert_episodes"] + m["false_alerts"], test_hours=len(g)))
    return pd.DataFrame(rows)


def wanbc(t, w):
    t = t.set_index("p").reindex(P_GRID)
    return float(((t.D - P_GRID * t.A) / (t.N * (1 - P_GRID))).to_numpy() @ w)


def op(t, hours):
    r = t.set_index("p").loc[R_OP]
    return dict(recall=r.D / r.N if r.N else np.nan, **{"FA/mo": r.FA / hours * HOURS_PER_MONTH})


def main():
    global RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=RUNS.name)
    RUNS = REPO / "lightning_logs" / ap.parse_args().exp
    print("runs:", RUNS)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(v, s) for v in VARIANTS for s in SEEDS
            if (run_dir(v, s) / "artifacts/cv/operational_scores.parquet").exists()]
    missing = [(v, s) for v in VARIANTS for s in SEEDS if (v, s) not in jobs]
    if missing:
        print("missing (skipped):", missing)
    with Pool(min(len(jobs), 8), initializer=init) as p:
        tal = pd.concat(p.map(fold_tallies, jobs), ignore_index=True)
    tal.to_csv(OUT / "tallies.csv", index=False)
    W = pd.read_csv(REPO / "slides/data/simple_cost_loss_weights.csv", index_col=0)["simple: expected loss"]
    w = W.to_numpy() / W.sum()

    rows = []
    for (v, s), g in tal.groupby(["variant", "seed"]):
        fm = pd.read_csv(run_dir(v, s) / "artifacts/cv/fold_metrics.csv").set_index("fold")
        for f, gf in g.groupby("fold"):
            hrs = int(gf.test_hours.iloc[0])
            rows.append(dict(variant=v, seed=s, fold=str(f), events=int(gf.N.iloc[0]), test_hours=hrs,
                             wanbc=wanbc(gf, w), **op(gf, hrs),
                             **{k: fm.loc[f, k] for k in (*FC, "fold_auc", "fold_auprc")}))
        pooled = g.groupby("p", as_index=False)[["D", "N", "A", "FA"]].sum()
        wt = g.drop_duplicates("fold").set_index("fold").test_hours
        rows.append(dict(variant=v, seed=s, fold="pooled", events=int(pooled.N.iloc[0]), test_hours=int(wt.sum()),
                         wanbc=wanbc(pooled, w), **op(pooled, wt.sum()),
                         **{k: float(np.average(fm.loc[wt.index, k], weights=wt)) for k in FC},
                         fold_auc=np.nan, fold_auprc=np.nan))
    per_run = pd.DataFrame(rows).rename(columns={**FC, **EW})
    per_run.to_csv(OUT / "per_run.csv", index=False)

    metrics = list(FC.values()) + list(EW.values()) + ["recall", "FA/mo"]
    out = []
    for fold in per_run.fold.unique():
        for metric in metrics:
            d = per_run[per_run.fold.eq(fold)].pivot(index="seed", columns="variant", values=metric)
            if d.isna().all().all():
                continue
            for v in VARIANTS[1:]:
                diff = (d[v] - d["full"]).dropna()
                worse = (diff > 0) if metric in LOWER_BETTER else (diff < 0)
                out.append(dict(fold=fold, metric=metric, variant=v, full=d["full"].mean(), value=d[v].mean(),
                                diff=diff.mean(), rel_pct=100 * diff.mean() / abs(d["full"].mean()),
                                seeds=len(diff), seeds_worse=int(worse.sum())))
    per_fold = pd.DataFrame(out)
    per_fold.to_csv(OUT / "per_fold.csv", index=False)
    pd.set_option("display.width", 250)
    print(per_run.groupby(["variant", "fold"])[metrics].mean().round(4).to_string())


if __name__ == "__main__":
    main()
