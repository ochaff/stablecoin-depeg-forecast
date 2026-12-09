"""Onset-threshold sensitivity of the early-warning comparison: WA-NBC of every model when the 15 bp onset threshold
is moved to 10-20 bp, on the 2024 CV and on the holdout (slides/threshold_sensitivity.ipynb).

    .venv/bin/python slides/compute_threshold_sensitivity.py
    -> slides/data/threshold_sensitivity/{tallies,wanbc,events,loss,prior_weights}.csv,
       slides/tables/wanbc_10bp.tex (tab:wanbc at 10 bp, paper appendix)

What changes with the threshold k: the onsets (declustered |d| >= k, 24 h reset), the timely-warning target (onset in
2-24 h), the classifiers' Platt map (fitted against the onset label at k) and the event-state mask (no alert at
hours with |d| >= k in the last 24 h). What does not: the CV folds (placed by the 15 bp onsets), the 2-24 h window,
12 h alert reset and the decision rule "act when P >= r".

Cost-loss prior of WA-NBC: recomputed per threshold (column wanbc), the simple expected-loss prior of
compute_simple_cost_loss_prior.py fitted on that threshold's pre-holdout onsets, L = peak |minute-close deviation| of
the pool over the onset hour + 24 h (swaps from fetch_event_swaps.py --thresholds ...). Lower thresholds add smaller
events, so E[L] falls and the weight moves to larger r. wanbc_fixed keeps the paper's 15 bp prior, for comparison.

Scores at k (runs of scripts/run_threshold_sensitivity.sh in lightning_logs/earlywarning_threshold_sens_2026-12-09;
k = 15 uses the paper's runs):
  forecasters, CV       exceedance max_{h=2..24} P(|d_{t+h}| >= k) stored by the per-fold refits (columns p_<k>),
                        15 bp included (the refits' own score; within ~0.01 of the paper's runs)
  forecasters, holdout  the same probability from the stored holdout quantile grids (preds_test_set.pkl)
  classifiers           retrained per k on the same folds (CV) / the same pre-holdout fit (holdout)
  Kumo                  retrained per k in its Quantlet 8 pipeline (cv_model_comparison.py --fold_threshold 15,
                        kumo_native_holdout_seeds.py --threshold k), same specification as the paper
At k = 15 the numbers equal slides/data/paper/wanbc.csv (checked at the end) except the CV forecasters (refits).
"""
from __future__ import annotations

import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "slides")]
import threshold_free_eval as T  # noqa: E402
import compute_results as CR  # noqa: E402
from early_warning.events import build_target, event_onsets, score_events  # noqa: E402
from holdout_exceedance_eval import exceedance  # noqa: E402

THRESHOLDS = (10, 12, 15, 18, 20)
OUT = REPO / "slides/data/threshold_sensitivity"
EXP = REPO / "lightning_logs/earlywarning_threshold_sens_2026-12-09"
POOL = CR.POOL
TREES_HO = REPO / "lightning_logs/earlywarning_trees_holdout_2026-11-23"
KUMO_CV = CR.Q8 / "lightning_logs/kumo_threshold_sens_2026-12-09"
KUMO_HO = CR.Q8 / "artifacts/kumo_context_design_holdout"
S12 = CR.S12
P_GRID = np.round(np.arange(0.01, 0.501, 0.01), 4)
MASK_HOURS = 24
SEEDS = (1233, 7, 42)
TREES = {"XGBoost": "xgboost", "LightGBM": "lightgbm", "CatBoost": "catboost", "Random forest": "random_forest",
         "TabICL": "tabicl_v2"}
FAMILY = {"SCQF": "forecaster", "TiDE": "forecaster", "TimeXer": "forecaster", "GARCH-t": "forecaster",
          "ARIMA": "forecaster", **{m: "classifier" for m in (*TREES, "Kumo", "SCQF classifier")}}


# ------------------------------------------------------------------------------------------------ run discovery
def cv_runs(model, k):
    """[(run label, run dir, score column)] of a model's CV runs at threshold k (empty if not run yet)."""
    def fc(pattern):
        """Forecasters: the threshold-sensitivity refits at every k (15 bp = their own score column), so one fit
        serves the whole curve; the paper's 15 bp runs only if the refits are missing."""
        runs = [d for d in sorted(EXP.glob(pattern)) if (d / "artifacts/cv/operational_scores.parquet").exists()]
        if runs:
            return [(d.name, d, "probability" if k == 15 else f"p_{k:g}") for d in runs]
        return [(d.name, d, "probability") for d in sorted(POOL.glob(pattern))] if k == 15 else []
    if model == "SCQF":
        return fc("fc_full_seed*_ANGEL_fc_exceedance_alpha_0.1")
    if model in ("TiDE", "TimeXer"):
        return fc(f"bench_{model.lower()}_sg_seed*_{model}_SG_fc_exceedance_alpha_0.1")
    if model == "GARCH-t":
        return fc("bench_garch_t_seed1_GARCH_t_fc_exceedance_alpha_0.1")
    if model == "ARIMA":
        return fc("bench_arima_seed1_ARIMA_fc_exceedance_alpha_0.1")
    if model == "Kumo":                                # Quantlet 8 runs (scripts/run_threshold_sensitivity.sh kumo)
        if k == 15:
            return [(d.name, d, "probability") for d in CR.CV_MODELS["Kumo"][1]]
        return [(d.name, d, "probability") for d in sorted(KUMO_CV.glob(f"all_t{k:g}_seed*_kumo_tabular_alpha_1.0"))
                if (d / "artifacts/cv/operational_scores.parquet").exists()]
    tag = TREES.get(model, "ANGEL")
    root, pat = (POOL, f"full_seed*_{tag}_alpha_0.1") if k == 15 else (EXP, f"full_t{k}_seed*_{tag}_alpha_0.1")
    return [(d.name, d, "probability") for d in sorted(root.glob(pat))
            if (d / "artifacts/cv/operational_scores.parquet").exists()]


def scqf_holdout_paths():
    man = pd.read_csv(REPO / "slides/data/ablation/run_manifest.csv")
    man = man[man.variant.eq("full") & man.seed.isin(CR.SCQF_SEEDS)].sort_values("seed")
    return [(f"seed{s}", REPO / p) for s, p in zip(man.seed, man.path)]


def holdout_sources(model, k):
    """[(run label, kind, source)]: kind 'pkl' (quantile grid), 'run' (classifier run dir) or 'col' (scores column)."""
    if model == "SCQF":
        return [(lab, "pkl", p) for lab, p in scqf_holdout_paths()]
    if model in ("TiDE", "TimeXer"):
        folder = CR.SPLINE[model]
        return [(f"seed{s}", "pkl", d / "preds_test_set.pkl")
                for d, s in [(S12 / folder, 1)] + [(S12 / f"{folder}_seed{s}", s) for s in (7, 42)]]
    if model in ("GARCH-t", "ARIMA"):
        return [("seed1", "pkl", REPO / "benchmark_outputs" / {"GARCH-t": "garch_student_t", "ARIMA": "arima"}[model]
                 / "preds_test_set.pkl")]
    if model == "Kumo":
        if k == 15:
            return [(c, "col", c) for c in HOLD_COLS["Kumo"]]
        return [(f.stem.split("_")[-1], "file", f) for f in sorted(KUMO_HO.glob(f"holdout_predictions_native_t{k:g}_seed*.parquet"))]
    if model == "SCQF classifier":
        return []                                                      # CV only, as in the paper
    tag = TREES[model]
    root, pat = (TREES_HO, f"holdout*_seed*_{tag}_alpha_0.1") if k == 15 else (EXP, f"holdout_t{k}_seed*_{tag}_alpha_0.1")
    return [(d.name, "run", d) for d in sorted(root.glob(pat)) if (d / "artifacts/cv/operational_scores.parquet").exists()]


# ------------------------------------------------------------------------------------------------ evaluation
G = {}


def init():
    ew, context, ctx_cv, _ = CR.setup()
    h, series = CR.holdout_scores(context)
    G.update(ew=ew, context=context, ctx_cv=ctx_cv, absd=context.set_index("timestamp").depeg_bps.abs(),
             times=h.index, h=h)


def onset_labels(frame, ctx, k):
    ew = G["ew"]
    y, obs, _ = build_target(frame, ctx, k, ew.min_lead_hours, ew.max_lead_hours, ew.depeg_event_reset_hours)
    return np.where(obs, y, np.nan)


def tallies(frame, pc, events, ctx, k):
    """Tallies of 'act when pc >= p' for p in P_GRID, event-state mask at k applied (the paper's rule), with the
    lead-time-aware loss terms of compute_calibrated._policy_tallies (avoided, perfect)."""
    absd = G["absd"]
    held = absd.ge(k).astype(float).rolling(f"{MASK_HOURS}h").max()
    held = held.reindex(pd.DatetimeIndex(pd.to_datetime(frame.timestamp, utc=True))).fillna(0).to_numpy() > 0
    pc = np.where(held, 0.0, np.asarray(pc, float))
    rows = []
    for p in P_GRID:
        m = score_events(frame, pc, p, events, CR.MIN_LEAD, CR.MAX_LEAD, CR.COOLDOWN, outcome_context=ctx)
        avoided = perfect = 0.0
        for o in m["_event_outcomes"]:
            e = o["event_time"]
            peak = absd.loc[e:e + pd.Timedelta(hours=CR.PEAK_HOURS)].max()
            perfect += max(peak - absd.get(e - pd.Timedelta(hours=CR.MAX_LEAD), np.nan), 0.0)
            if o["detected"]:
                avoided += max(peak - absd.get(e - pd.Timedelta(hours=o["lead_hours"]), np.nan), 0.0)
        rows.append(dict(p=p, D=m["detected"], N=m["events"], A=m["timely_alert_episodes"] + m["false_alerts"],
                         F=m["false_alerts"], H=m["false_alert_exposure_hours"], avoided=avoided, perfect=perfect))
    return pd.DataFrame(rows)


def read_scores(run, col):
    s = pd.read_parquet(run / "artifacts/cv/operational_scores.parquet")
    s["timestamp"] = pd.to_datetime(s.timestamp, utc=True)
    return s.rename(columns={col: "score"})


def cv_job(job):
    model, k, label, run, col = job
    ctx_cv, ew = G["ctx_cv"], G["ew"]
    events = event_onsets(G["context"], k, ew.depeg_event_reset_hours)
    prob = FAMILY[model] == "classifier"
    s = read_scores(run, col)
    out = []
    for f, g in s.groupby("fold"):
        test = g[g.split.eq("test")].sort_values("timestamp").reset_index(drop=True)
        sc = test.score.to_numpy(float)
        if prob:                                     # Platt per fold on its validation block, label at k
            val = g[g.split.eq("validation")].sort_values("timestamp").reset_index(drop=True)
            yv = onset_labels(val, ctx_cv[ctx_cv.timestamp <= val.timestamp.iloc[-1]], k)
            x = T._feature(val.score.to_numpy(float), True)
            ok = np.isfinite(x) & np.isfinite(yv)
            sc = T.platt(x[ok], yv[ok])(T._feature(sc, True))
        out.append(tallies(test, sc, events, ctx_cv, k).assign(fold=f))
    t = pd.concat(out).groupby("p", as_index=False)[["D", "N", "A", "F", "H", "avoided", "perfect"]].sum()
    return t.assign(threshold=k, period="CV", model=model, run=label)


def cv_oos(model, k):
    """Pooled CV test-fold scores of a classifier at k and their onset labels (for the holdout Platt map)."""
    xs, ys = [], []
    for _, run, col in cv_runs(model, k):
        s = read_scores(run, col)
        for _, g in s[s.split.eq("test")].groupby("fold"):
            g = g.sort_values("timestamp").reset_index(drop=True)
            xs.append(g.score.to_numpy(float)); ys.append(onset_labels(g, G["ctx_cv"], k))
    return np.concatenate(xs), np.concatenate(ys)


def holdout_job(job):
    model, k, label, kind, src = job
    context, times = G["context"], G["times"]
    events = event_onsets(context, k, G["ew"].depeg_event_reset_hours)
    if kind == "pkl":
        A = pickle.load(open(src, "rb"))
        t = (pd.DatetimeIndex(pd.to_datetime(A["cutoff_idx"], unit="us", utc=True)) if "cutoff_idx" in A
             else pd.DatetimeIndex(pd.to_datetime(A["meta"]["cutoff"])))
        t = t.tz_localize("UTC") if t.tz is None else t
        sc = pd.Series(exceedance(A["Q"], np.asarray(A["u_grid"]), k, CR.MIN_LEAD, CR.MAX_LEAD), t).reindex(times)
    elif kind == "col":
        sc = G["h"][src]
    elif kind == "file":                                 # Kumo holdout scores (timestamp, probability)
        f = pd.read_parquet(src)
        sc = pd.Series(f.probability.to_numpy(float), pd.to_datetime(f.timestamp, utc=True)).reindex(times)
    else:
        s = pd.read_parquet(src / "artifacts/cv/operational_scores.parquet")
        s = s[s.split.eq("test")]
        sc = pd.Series(s.probability.to_numpy(float), pd.to_datetime(s.timestamp, utc=True)).reindex(times)
    sc = sc.to_numpy(float)
    if FAMILY[model] == "classifier":                # Platt map fitted on the 2024 CV out-of-sample scores at k
        x, y = cv_oos(model, k)
        x = T._feature(x, True)
        ok = np.isfinite(x) & np.isfinite(y)
        sc = T.platt(x[ok], y[ok])(T._feature(sc, True))
    frame = pd.DataFrame({"timestamp": times, "depeg_bps": context.set_index("timestamp").depeg_bps.reindex(times).to_numpy()})
    return tallies(frame, sc, events, context, k).assign(threshold=k, period="holdout", model=model, run=label)


def run_job(job):
    return cv_job(job[1:]) if job[0] == "CV" else holdout_job(job[1:])


# ------------------------------------------------------------------------------------------------ summaries
def loss_by_threshold(context, thresholds):
    """Loss L of every pre-holdout onset at each threshold, as in compute_simple_cost_loss_prior.py: peak |minute-close
    deviation| (bp) of the pool over [onset, onset + 25 h), from the swaps of fetch_event_swaps.py --thresholds.
    Same sample period as the paper's 15 bp prior: onsets from its first event (the LP simulation's warm-up drops the
    2022-05-11 Terra onset there) to the holdout start."""
    import compute_simple_cost_loss_prior as SP
    sw = pd.read_parquet(OUT / "swaps.parquet")
    sw = sw.assign(bp=(sw.P - 1) * 1e4).set_index("time").sort_index()
    sims = pd.read_csv(REPO / "slides/data/cost_loss_sims.csv", parse_dates=["t"])
    t0 = sims[sims.kind.eq("event")].dropna(subset=["peak"]).t.min()
    h0 = pd.Timestamp("2025-01-15 18:00", tz="UTC")
    rows = []
    for k in thresholds:
        for t in event_onsets(context, k, 24.0):
            if t < t0 or t >= h0:
                continue
            g = sw.loc[t:t + pd.Timedelta(hours=25) - pd.Timedelta(seconds=1), "bp"]
            rows.append(dict(threshold=k, onset=t, L=g.groupby(g.index.floor("min")).last().abs().max()))
    return pd.DataFrame(rows)


def prior_weights(L):
    """Simple expected-loss prior per threshold, all events and without the March 2023 USDC event
    (compute_simple_cost_loss_prior.py with that threshold's events, same random stream)."""
    import compute_simple_cost_loss_prior as SP
    W = {}
    for k, g in L.groupby("threshold"):
        g = g.sort_values("onset")
        rng = np.random.default_rng(SP.SEED)
        for name, LL in (("simple", g.L.to_numpy()), ("excl", g.loc[g.onset.ne(SP.EXCL), "L"].to_numpy())):
            r = SP.draws(LL, rng, "mean")
            W[(name, k)] = SP.kde(np.clip(r[r <= 0.5], 0.01, None))
    W = pd.DataFrame(W, index=pd.Index(P_GRID, name="r"))
    W.columns.names = ["prior", "threshold"]
    return W


def wanbc(t, W):
    """WA-NBC with the threshold's own priors, as the paper's columns (wanbc = simple, wanbc_excl = excl. USDC,
    wanbc_lead = lead-time-aware value under the simple prior), and with the paper's 15 bp prior held fixed
    (wanbc_fixed)."""
    fixed = pd.read_csv(REPO / "slides/data/simple_cost_loss_weights.csv", index_col=0)["simple: expected loss"]
    assert np.allclose(fixed.index.to_numpy(), P_GRID)
    fixed = fixed.to_numpy() / fixed.sum()
    rows = []
    for (k, period, model), g in t.groupby(["threshold", "period", "model"]):
        V = g.pivot(index="run", columns="p", values="V")[P_GRID].to_numpy()
        Vl = g.pivot(index="run", columns="p", values="V_lead")[P_GRID].to_numpy()
        r = dict(threshold=k, period=period, model=model, family=FAMILY[model], runs=len(V), events=int(g.N.iloc[0]))
        for name, v in (("wanbc", V @ W["simple", k].to_numpy()), ("wanbc_excl", V @ W["excl", k].to_numpy()),
                        ("wanbc_lead", Vl @ W["simple", k].to_numpy()), ("wanbc_fixed", V @ fixed)):
            r.update({name: v.mean(), f"{name}_min": v.min(), f"{name}_max": v.max()})
        r["V01"] = V[:, list(P_GRID).index(0.1)].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    init()
    HOLD_COLS["Kumo"] = [c for c in G["h"].columns if c.startswith("Kumo")]
    jobs = []
    for k in [float(x) if "." in x else int(x) for x in sys.argv[1:]] or THRESHOLDS:
        for m in FAMILY:
            jobs += [("CV", m, k, lab, run, col) for lab, run, col in cv_runs(m, k)]
            jobs += [("holdout", m, k, lab, kind, src) for lab, kind, src in holdout_sources(m, k)]
    print(f"{len(jobs)} runs", flush=True)
    with Pool(12, initializer=init) as p:
        t = pd.concat(p.map(run_job, jobs, chunksize=1), ignore_index=True)
    t["V"] = (t.D - t.p * t.A) / (t.N * (1 - t.p))
    C = t.p * t.perfect / t.N                                       # compute_value_curves.curves
    t["V_lead"] = (t.avoided - C * t.A) / (t.perfect - C * t.N)
    t.to_csv(OUT / "tallies.csv", index=False)
    L = loss_by_threshold(G["context"], sorted(t.threshold.unique()))
    L.to_csv(OUT / "loss.csv", index=False)
    W = prior_weights(L)
    W.to_csv(OUT / "prior_weights.csv")
    paper_w = pd.read_csv(REPO / "slides/data/simple_cost_loss_weights.csv", index_col=0)
    if ("simple", 15) in W:
        for name, col in (("simple", "simple: expected loss"), ("excl", "simple: excl. USDC 2023-03")):
            assert np.allclose(W[name, 15].to_numpy(), paper_w[col].to_numpy() / paper_w[col].sum()), \
                f"15 bp {name} prior differs from the paper"
    print(L.groupby("threshold").L.describe()[["count", "mean", "50%"]].round(1).assign(
        mean_r=[float(P_GRID @ W["simple", k]) for k in sorted(L.threshold.unique())]).to_string())
    s = wanbc(t, W)
    s.to_csv(OUT / "wanbc.csv", index=False)

    # events per threshold (CV test folds, holdout)
    ev = t.groupby(["threshold", "period"]).N.max().unstack()
    ev.to_csv(OUT / "events.csv")
    print(ev.to_string())

    # check: k = 15 reproduces the paper's WA-NBC (slides/data/paper/wanbc.csv, simple prior, headline probability)
    paper = pd.read_csv(REPO / "slides/data/paper/wanbc.csv")
    paper = paper[~paper.model.str.startswith("Ablation")].set_index(["period", "model"])
    for mine_col, paper_col in (("wanbc", "WA-NBC simple"), ("wanbc_excl", "WA-NBC simple excl. USDC"),
                                ("wanbc_lead", "WA-NBC lead")):
        mine = s[s.threshold.eq(15)].set_index(["period", "model"])[mine_col]
        chk = pd.concat([mine, paper[paper_col]], axis=1, keys=["here", "paper"]).dropna()
        chk["diff"] = chk.here - chk.paper
        refit = chk.index.isin([("CV", m) for m in ("SCQF", "TiDE", "TimeXer", "GARCH-t", "ARIMA")])
        assert chk[~refit]["diff"].abs().max() < 1e-5, f"k = 15 does not reproduce the paper's {paper_col}"
        print(f"{paper_col}: k = 15 equals the paper (max diff {chk[~refit]['diff'].abs().max():.1e}); CV forecaster refits differ by "
              + ", ".join(f"{m} {d:+.3f}" for (_, m), d in chk[refit]["diff"].items()))
    for k in TEX_THRESHOLDS:
        if k in s.threshold.values:
            write_tex(s, k)
    pd.set_option("display.width", 200)
    print(s.pivot_table(index=["period", "model"], columns="threshold", values="wanbc").round(3).to_string())


# ------------------------------------------------------------------------------------------------ LaTeX
TEX_THRESHOLDS = (10,)
TEX_ORDER = ["SCQF", "TiDE", "TimeXer", "GARCH-t", "ARIMA", "Kumo", "TabICL", "CatBoost", "XGBoost", "LightGBM",
             "Random forest", "SCQF classifier"]                    # = compute_value_curves.ORDER (paper table rows)
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
         10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen"}


def write_tex(s, k):
    """Sensitivity version of tab:wanbc (compute_value_curves.py) at onset threshold k ->
    slides/tables/wanbc_<k>bp.tex; same layout, models and columns."""
    d = s[s.threshold.eq(k)].set_index(["model", "period"])
    n_ho = int(d.xs("holdout", level="period").events.iloc[0])
    n_cv = int(d.xs("CV", level="period").events.iloc[0])

    def cell(m, period, col):
        if (m, period) not in d.index:
            return "--"
        r = d.loc[(m, period)]
        out = f"{r[col]:.3f}"
        if r.runs > 1:
            out += rf" {{\scriptsize [{r[col + '_min']:.2f}, {r[col + '_max']:.2f}]}}"
        return out.replace("-", "$-$")

    lines = [r"% generated by slides/compute_threshold_sensitivity.py -- do not edit by hand",
             r"\begin{table}[pos=!htbp,align=\centering]",
             rf"\caption{{Sensitivity of Table~\ref{{tab:wanbc}} to the event threshold: WA-NBC with events defined "
             rf"as onsets of $|d|\ge {k}$\,bps instead of 15\,bps ({n_cv} CV test events, {WORDS.get(n_ho, n_ho)} "
             rf"holdout events). The training target, the classifiers' Platt recalibration, the event reset window "
             rf"and the cost--loss priors (refitted on the pre-holdout {k}\,bps onsets) all move to {k}\,bps; the CV "
             rf"folds, lead window and decision rule are those of Table~\ref{{tab:wanbc}}. Forecasters are not "
             rf"retrained: their exceedance probability is read at {k}\,bps from the same predictive distributions "
             rf"(CV: refits of the paper's runs, within 0.002 of their 15\,bps WA-NBC); direct classifiers are "
             rf"retrained on the {k}\,bps target. Brackets: range over seeds. "
             rf"0 = never alerting, 1 = perfect warnings.}}",
             rf"\label{{tab:wanbc_{k}bp}}", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l l rrr rrr@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{CV 2024} & \multicolumn{3}{c}{Holdout 2025--26} \\",
             r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
             r"Model & Prob. & simple & excl.\ USDC & lead & simple & excl.\ USDC & lead \\", r"\midrule"]
    last = None
    for m in TEX_ORDER:
        if not any((m, p) in d.index for p in ("CV", "holdout")):
            continue
        if last is not None and FAMILY[m] != last:
            lines.append(r"\addlinespace[2pt]")
        last = FAMILY[m]
        prob = "Platt" if FAMILY[m] == "classifier" else "raw"
        lines.append(f"{m} & {prob} & " + " & ".join(cell(m, p, c) for p in ("CV", "holdout")
                                                     for c in ("wanbc", "wanbc_excl", "wanbc_lead")) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    out = REPO / f"slides/tables/wanbc_{k}bp.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"-> {out}")


HOLD_COLS = {}

if __name__ == "__main__":
    main()
