"""Builds earlywarning_cv_vs_quantlet8.ipynb (pooled 15 bp early-warning CV + holdout). Run from the repo root:
    python scripts/build_earlywarning_notebook.py && jupyter nbconvert --execute --inplace earlywarning_cv_vs_quantlet8.ipynb
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Early warning of 15 bp USDC/USDT depegs: forecasters, classifiers and Quantlet 8 on one CV

This notebook pools every early-warning score evaluated on the 2024 cross-validation of this repository
(experiment `earlywarning_pool_15bps_2026-11-19`) and on the 2025-26 holdout:

| family | models | how the hourly score is made |
|---|---|---|
| **forecaster → exceedance** | ANGEL (feature sets full / core / no market / without Uniswap curve / price-only), GARCH-t, ARIMA, TiDE, TimeXer, naive random walk | the forecaster is retrained per fold; $S_t=\max_{h=2..24}P(\lvert d_{t+h}\rvert\ge 15)$ from its quantile forecasts |
| forecaster + exceedance head | ANGEL | logistic head on the forecast's exceedance probabilities + current $\lvert d\rvert$ |
| sequence classifiers | ANGEL, TimeXer, TiDE, iTransformer trained directly on the onset label | (superseded: see section 3) |
| trees / tabular FMs | XGBoost, LightGBM, CatBoost, random forest, TabICL-v2, Kumo-Tabular (3 seeds) | Quantlet 8 models retrained on this repo's folds |
| Quantlet 8 Kumo context runs | Kumo with price-bin context / all-rows context (3 seeds each) | Quantlet 8's own runs, same folds |
| naive baselines | current $\lvert d\rvert$, 24 h max $\lvert d\rvert$ | no training |

**Protocol (identical for every score).** Four expanding, event-balanced folds over 2024 (48 h embargo, last 30 % of
training = validation); **18 declustered 15 bp onsets** (24 h reset); a warning is timely 2-24 h before onset;
already-depegged hours, hours inside the 2 h minimum lead and hours with an unobserved future are censored from the
hourly metrics (AUC, AUPRC, Brier). Alerts are episodes with a 12 h quiet reset. Cost-loss value
$V(r)=(D-rA)/(N(1-r))$ with $D$ events caught, $N$ events and $A$ alert episodes acted on (timely + false); alerts
pay off for $r=C/L<r^*=D/A$ (break-even).

**Alert policies.** (i) Neyman-Pearson (NP): per fold, the cutoff is the order statistic of the validation negatives
(thinned to one per 24 h) that bounds the hourly FPR at 8 % with 95 % confidence. (ii) $P\ge r$: a fixed probability
level, nothing fitted. (iii) $P_{cal}\ge r$: Platt-recalibrated on each fold's validation block, then the Bayes rule of
a user with $C/L=r$. (iv) Threshold-free: every cutoff, summarised by areas (section 6).

Refresh the inputs with
```bash
python cv_earlywarning_report.py --experiment_name earlywarning_pool_15bps_2026-11-19 --include_experiment_dir \
  "../onchain-insights/8. Early-Warning Classifier Cross Validation/lightning_logs/kumo_context_cv_2026-11-18" \
  "../onchain-insights/8. Early-Warning Classifier Cross Validation/lightning_logs/cv_reproduction_2026-11-18_seeds"
python threshold_free_eval.py      # policies (ii)-(iv), CV + holdout
python cost_loss_curves.py         # V(r) curves, ANGEL vs Kumo / GARCH / ARIMA / |d|
python holdout_exceedance_eval.py  # holdout forecasters
```
""")

code(r"""
import os, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REPO = Path(os.environ.get("DEPEG_FORECAST_REPO", Path.cwd()))
assert (REPO / "early_warning").is_dir(), "run this notebook from the stablecoin-depeg-forecast root"
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 240, "display.max_columns", 60, "display.precision", 3)

EXPERIMENT = "earlywarning_pool_15bps_2026-11-19"
POOL = REPO / "lightning_logs" / EXPERIMENT
REPORT = POOL / "report_np_fpr0.08"
FIG = REPO / "figs" / "earlywarning_cv"
HOLDOUT = REPO / "lightning_logs" / "holdout_exceedance_eval"

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10, "lines.linewidth": 2})
# fixed categorical order (validated palette); grey dashed = no-training baseline
COLOR = {"ANGEL": "#2a78d6", "Kumo": "#eb6834", "Kumo all": "#1baf7a", "GARCH-t": "#eda100", "ARIMA": "#8e5bd0",
         "|d|": "#6b6b6b"}
""")

md("## 1. Runs")
code(r"""
LABEL = {"ANGEL_fc_exceedance": "ANGEL forecast → exceedance", "ANGEL_fc_head": "ANGEL forecast + head",
         "GARCH_t_fc_exceedance": "GARCH-t", "ARIMA_fc_exceedance": "ARIMA", "TiDE_NF_fc_exceedance": "TiDE (forecaster)",
         "TimeXer_NF_fc_exceedance": "TimeXer (forecaster)", "Naive_RW_fc_exceedance": "naive random walk",
         "ANGEL": "ANGEL classifier", "TimeXer": "TimeXer classifier", "TiDE": "TiDE classifier",
         "iTransformer": "iTransformer classifier", "xgboost": "XGBoost", "lightgbm": "LightGBM",
         "catboost": "CatBoost", "random_forest": "random forest", "tabicl_v2": "TabICL-v2",
         "kumo_tabular": "Kumo-Tabular", "naive_abs_depeg": "|d| now", "naive_max_abs_depeg_24h": "max |d| 24 h"}

def family(r):
    m = r.model_name
    if m.startswith("naive_"):
        return "naive baseline"
    if m.endswith("_fc_exceedance"):
        return "forecaster → exceedance"
    if m.endswith("_fc_head"):
        return "forecaster + head"
    if m in ("ANGEL", "TimeXer", "TiDE", "iTransformer"):
        return "sequence classifier"
    if m in ("tabicl_v2", "kumo_tabular"):
        return "Quantlet 8 Kumo context" if r.source != EXPERIMENT else "tabular FM"
    return "tree"

def label(r):
    if r.source == EXPERIMENT:
        return LABEL.get(r.model_name, r.model_name)
    if r.run_name.startswith("recent_price"):
        return "Kumo, price-bin context (Q8)"
    if r.run_name.startswith("recent_seed"):
        return "Kumo, recent context (Q8)"
    return "Kumo, all-rows context (Q8)"

summary = pd.read_csv(REPORT / "cv_summary.csv")
summary["source"] = summary.source.fillna(EXPERIMENT)
q8 = ~summary.source.eq(EXPERIMENT)
summary = summary[~q8 | summary.run_name.str.startswith(("recent", "all_", "lead6_24_threshold_15_alpha_1.0"))].copy()
summary["family"] = summary.apply(family, axis=1)
summary["model"] = summary.apply(label, axis=1)
summary["feature_set"] = summary.feature_set.str.replace("without:", "without_", regex=False)
summary.loc[summary.family.eq("Quantlet 8 Kumo context"), "feature_set"] = "full"
print(f"{len(summary)} runs, {int(summary.cv_eligible_events.iloc[0])} pooled events, "
      f"{int(summary.cv_false_alert_exposure_hours.iloc[0])} test exposure hours")
(summary.groupby(["family", "model", "feature_set"])
 .agg(runs=("run_name", "size"), seeds=("random_state", lambda s: sorted(set(s.dropna().astype(int)))))
 .reset_index())
""")

md(r"""
## 2. Headline: every score under the NP policy

Seed means (the `seeds` column gives the count). **Brier/BSS** are on the censored onset target and only meaningful
for scores that are probabilities: |d| is in bp and ARIMA's exceedance probability is ≈0.76 at every hour (its
predictive spread is huge), so their Brier is not interpretable. BSS $=1-BS/(\bar y(1-\bar y))$ is averaged over
folds, so two scores with the same pooled Brier can differ in BSS when their errors fall in folds with different
base rates. **r\*** = the C/L below which acting on the alerts pays off.
""")
code(r"""
COLS = {"cv_brier_score_mean": "Brier", "cv_brier_skill_score_mean": "BSS", "cv_auc_mean": "AUC",
        "cv_auprc_mean": "AUPRC", "cv_events_detected": "caught /18", "cv_false_alerts_per_month": "false alerts/mo",
        "cv_median_lead_hours": "lead h", "cv_breakeven_cost_loss": "r* (pays if C/L <)",
        "cv_value_r0p05": "V(0.05)", "cv_value_r0p1": "V(0.1)", "cv_value_r0p2": "V(0.2)"}

def seed_table(df):
    g = df.groupby(["family", "model", "feature_set"])
    t = g[list(COLS)].mean().rename(columns=COLS)
    t["V(0.1) sd"] = g.cv_value_r0p1.std()
    t["seeds"] = g.size()
    return t.reset_index()

nonprob = summary.model_name.isin(["naive_abs_depeg", "naive_max_abs_depeg_24h", "ARIMA_fc_exceedance",
                                   "Naive_RW_fc_exceedance"])
summary.loc[nonprob, ["cv_brier_score_mean", "cv_brier_skill_score_mean"]] = np.nan
main = summary[summary.feature_set.isin(["full", "price_only"]) | summary.family.eq("forecaster → exceedance")]
head = seed_table(main[~main.family.isin(["forecaster + head"])])
head = head[~(head.family.isin(["tree", "tabular FM", "sequence classifier"]) & head.feature_set.ne("full"))]
head = head.sort_values("V(0.1)", ascending=False).reset_index(drop=True)
head.to_csv(REPORT / "notebook_headline.csv", index=False)
head.round(3)
""")

md(r"""
## 3. ANGEL forecasts vs. classifiers trained on the label

Same backbone, two uses: the ANGEL forecaster's exceedance probability, its exceedance head, and ANGEL trained as an
onset classifier. With about ten independent training events per fold, the classifiers overfit window patterns
(training AUC ≈ 0.9, test ≈ 0.55-0.75); the forecaster, trained on every hour's price path, transfers. The direct
classifiers are kept as an ablation only.
""")
code(r"""
abl = summary[summary.model_name.isin(["ANGEL_fc_exceedance", "ANGEL_fc_head", "ANGEL", "TimeXer", "TiDE",
                                        "iTransformer"])]
t = seed_table(abl)
t.pivot_table(index="model", columns="feature_set", values="V(0.1)").round(3)
""")

md(r"""
## 4. Feature sets: does liquidity information help?

ANGEL forecaster with five input sets (core = Uniswap v3 liquidity curve + price), and the retrained trees / tabular
FMs on the same sets, seed means ± sd. Positive Δ = better than price-only.
""")
code(r"""
fs_order = ["price_only", "core", "without_uniswap_v3_liquidity_curve", "no_market", "full"]
fsx = summary[summary.feature_set.isin(fs_order) & summary.family.isin(["forecaster → exceedance", "tree", "tabular FM"])
              & ~summary.model_name.isin(["GARCH_t_fc_exceedance", "ARIMA_fc_exceedance", "TiDE_NF_fc_exceedance",
                                          "TimeXer_NF_fc_exceedance", "Naive_RW_fc_exceedance"])]
agg = fsx.groupby(["model", "feature_set"]).agg(
    caught=("cv_events_detected", "mean"), caught_sd=("cv_events_detected", "std"),
    fa=("cv_false_alerts_per_month", "mean"), lead=("cv_median_lead_hours", "mean"),
    V01=("cv_value_r0p1", "mean"), V01_sd=("cv_value_r0p1", "std"), seeds=("run_name", "size")).reset_index()
base = agg[agg.feature_set.eq("price_only")].set_index("model")
agg["Δ caught vs price-only"] = agg.caught - agg.model.map(base.caught)
agg["Δ V(0.1) vs price-only"] = agg.V01 - agg.model.map(base.V01)
agg["feature_set"] = pd.Categorical(agg.feature_set, fs_order)
agg.sort_values(["model", "feature_set"]).round(3)
""")
code(r"""
ang = agg[agg.model.eq("ANGEL forecast → exceedance")].sort_values("feature_set")
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (col, sd, lab) in zip(axes, [("caught", "caught_sd", "events caught /18 (NP)"), ("lead", None, "median lead (h)"),
                                     ("V01", "V01_sd", "V(0.1) (NP)")]):
    x = np.arange(len(ang))
    ax.bar(x, ang[col], color=COLOR["ANGEL"], width=0.6, yerr=ang[sd].fillna(0) if sd else None,
           error_kw=dict(ecolor=INK2, lw=1, capsize=3))
    ax.set_xticks(x, [f"{f}\n(n={s})" for f, s in zip(ang.feature_set.astype(str).str.replace("without_uniswap_v3_liquidity_curve", "w/o Uni curve"), ang.seeds)],
                  fontsize=8)
    ax.set_title(lab, loc="left", fontsize=10)
    ax.grid(axis="x", visible=False)
fig.suptitle("ANGEL forecaster on the 2024 CV by input set (error bars: sd over seeds)", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(FIG / "angel_feature_sets.png", dpi=150); plt.show()
""")

md(r"""
## 5. Is it the model or the cutoff? Three alert policies

The NP cutoff is fitted per fold and its FPR guarantee is only approximate under serial correlation (negatives are
thinned to one per 24 h, and it bounds hourly FPR, not alert episodes). Two policies that fit **no cutoff on the
outcome rate**: $P\ge r$ (raw probability) and $P_{cal}\ge r$ (Platt map fitted on the fold's validation block, then
the Bayes rule for $C/L=r$; applies to |d| too).
""")
code(r"""
tf = pd.read_csv(FIG / "threshold_free_cv.csv")
pol = []
for pfx, name in [("P>=0.1 ", "P ≥ 0.1 (raw)"), ("Pcal>=0.1 ", "P_cal ≥ 0.1"), ("P>=0.05 ", "P ≥ 0.05 (raw)"),
                  ("Pcal>=0.2 ", "P_cal ≥ 0.2")]:
    cols = {f"{pfx}caught": "caught /18", f"{pfx}fa_pm": "false alerts/mo", f"{pfx}lead": "lead h",
            f"{pfx}rstar": "r*", f"{pfx}V0.05": "V(0.05)", f"{pfx}V0.1": "V(0.1)", f"{pfx}V0.2": "V(0.2)"}
    pol.append(tf[["model", "n_seeds"] + list(cols)].rename(columns=cols).assign(policy=name))
pol = pd.concat(pol)
TF2RUN = {"ANGEL full": ("ANGEL forecast → exceedance", "full"), "ANGEL core": ("ANGEL forecast → exceedance", "core"),
          "ANGEL w/o Uni curve": ("ANGEL forecast → exceedance", "without_uniswap_v3_liquidity_curve"),
          "ANGEL price-only": ("ANGEL forecast → exceedance", "price_only"), "GARCH-t": ("GARCH-t", "price_only"),
          "ARIMA": ("ARIMA", "price_only"), "TiDE": ("TiDE (forecaster)", "full"),
          "TimeXer": ("TimeXer (forecaster)", "full"), "Kumo price-bin": ("Kumo, price-bin context (Q8)", "full"),
          "Kumo all-rows": ("Kumo, all-rows context (Q8)", "full"), "|d| now": ("|d| now", "price_only")}
npm = summary.groupby(["model", "feature_set"])[["cv_events_detected", "cv_false_alerts_per_month",
                                                 "cv_breakeven_cost_loss", "cv_value_r0p1"]].mean()
np_rows = pd.DataFrame([{"model": k, "policy": "NP (FPR 0.08)", "caught /18": npm.loc[v, "cv_events_detected"],
                         "false alerts/mo": npm.loc[v, "cv_false_alerts_per_month"],
                         "r*": npm.loc[v, "cv_breakeven_cost_loss"], "V(0.1)": npm.loc[v, "cv_value_r0p1"]}
                        for k, v in TF2RUN.items() if v in npm.index])
pol = pd.concat([np_rows, pol], ignore_index=True)
order = ["NP (FPR 0.08)", "P ≥ 0.1 (raw)", "P ≥ 0.05 (raw)", "P_cal ≥ 0.1", "P_cal ≥ 0.2"]
wide = pol.pivot_table(index="model", columns="policy", values=["V(0.1)", "caught /18"])
wide = wide.reindex(columns=pd.MultiIndex.from_product([["V(0.1)", "caught /18"], order]))
wide.sort_values(("V(0.1)", "P_cal ≥ 0.1"), ascending=False).round(3)
""")
code(r"""
pol[pol.policy.isin(["P ≥ 0.1 (raw)", "P_cal ≥ 0.1"])].set_index(["policy", "model"]).round(3)
""")

md(r"""
## 6. Threshold-free comparison: event operating curve and area under the value envelope

* **Event operating curve** (an event-level ROC): best event recall reachable with at most $b$ false-alert episodes
  per month, over all cutoffs; summarised by its mean over $b\in[0,6]$ (pAUC).
* **Value envelope** $V^*(r)=\max_{\text{cutoff}}V(r)$, floored at 0 (never alerting), and its area over
  $r\in[0.01,0.5]$ (AUVC). This is the event-level version of a cost curve (Drummond & Holte 2006) / the potential
  value envelope (Richardson 2000). For a probability forecast, integrating the loss of the rule $P\ge r$ over a
  uniform $r$ gives the Brier score (Murphy diagram, Ehm et al. 2016; Hernández-Orallo, Flach & Ferri 2012); the
  envelope uses the best cutoff instead, so **envelope area = ranking ability, $P\ge r$ area = ranking +
  calibration**.
* In CV the sweep moves one *validation quantile* $q$ and each fold alerts above its own validation $q$-quantile (a
  single pooled cutoff is unfair to refitted models whose level shifts between folds, e.g. ARIMA). LOFO = range of
  the area when one fold is left out.
""")
code(r"""
tfh = pd.read_csv(FIG / "threshold_free_holdout.csv")
seeds = pd.read_csv(FIG / "threshold_free_cv_seeds.csv")
sd = seeds.groupby("model")[["q-sweep AUVC_0.5", "q-sweep pAUC_6"]].std().add_suffix(" sd")
cvt = tf.set_index("model")[["n_seeds", "q-sweep AUVC_0.5", "q-sweep AUVC_0.2", "q-sweep pAUC_6", "q-sweep recall@1",
                             "q-sweep recall@2", "q-sweep recall@4", "LOFO AUVC min", "LOFO AUVC max"]].join(sd)
cvt.columns = [c.replace("q-sweep ", "CV ") for c in cvt.columns]
hot = tfh.set_index("model")[["AUVC_0.5", "pAUC_6", "recall@1", "recall@2"]].add_prefix("holdout ")
cvt.join(hot, how="outer").sort_values("CV AUVC_0.5", ascending=False).round(3)
""")
code(r"""
cur = pd.read_csv(FIG / "threshold_free_curves.csv")
SHOW = {"ANGEL full": dict(color=COLOR["ANGEL"], ls="-", lw=2.4), "ANGEL price-only": dict(color=COLOR["ANGEL"], ls=":"),
        "Kumo price-bin": dict(color=COLOR["Kumo"]), "Kumo all-rows": dict(color=COLOR["Kumo all"]),
        "GARCH-t": dict(color=COLOR["GARCH-t"]), "ARIMA": dict(color=COLOR["ARIMA"]),
        "|d| now": dict(color=COLOR["|d|"], ls="--")}
area = {"CV": tf.set_index("model"), "holdout": tfh.set_index("model")}
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for i, period in enumerate(["CV", "holdout"]):
    for j, kind in enumerate(["operating", "envelope"]):
        ax = axes[i, j]
        for name, st in SHOW.items():
            g = cur[cur.period.eq(period) & cur.kind.eq(kind) & cur.series.eq(name)]
            if g.empty:
                continue
            key = ("q-sweep " if period == "CV" else "") + ("pAUC_6" if kind == "operating" else "AUVC_0.5")
            ax.plot(g.x, g.y, drawstyle="steps-post" if kind == "operating" else "default",
                    label=f"{name} ({area[period].loc[name, key]:.2f})", **{"lw": 2, **st})
        if kind == "operating":
            ax.set(xlabel="false-alert episodes per month (budget b)", ylabel="best event recall", ylim=(0, 1.02))
        else:
            ax.set(xlabel="cost-loss ratio r = C/L", ylabel="value envelope V*(r)", ylim=(0, 1), xlim=(0, 0.4))
        n = "18 events" if period == "CV" else "5 events"
        ax.set_title(f"{'CV 2024' if period == 'CV' else 'holdout 2025-26'} ({n}) · legend: "
                     f"{'pAUC' if kind == 'operating' else 'AUVC'}", loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
fig.suptitle("Threshold-free comparison (no cutoff selection; CV curves averaged over seeds)", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(FIG / "threshold_free_notebook.png", dpi=150); plt.show()
""")

md(r"""
## 7. Cost-loss curves: ANGEL vs Kumo, GARCH, ARIMA, |d|

$V(r)$ under the policies actually deployable: CV with the NP cutoff and with $P\ge r$; holdout with Kumo at the
cutoff Quantlet 8 chose on its own validation data and ANGEL with $P\ge r$; plus the ex-post best cutoff (upper
bound, a single pooled cutoff). The dotted line marks $r=0.06$, where Kumo all-rows led on the holdout envelope.
""")
code(r"""
cl = pd.read_csv(FIG / "cost_loss_kumo_vs_angel.csv")
CL_STYLE = {"ANGEL exceedance": dict(color=COLOR["ANGEL"], lw=2.4), "Kumo, price-bin context": dict(color=COLOR["Kumo"]),
            "Kumo, all-rows context": dict(color=COLOR["Kumo all"]), "GARCH-t exceedance": dict(color=COLOR["GARCH-t"]),
            "ARIMA exceedance": dict(color=COLOR["ARIMA"]), "|d| now": dict(color=COLOR["|d|"], ls="--")}
panels = [("CV", "NP policy"), ("CV", "act when P >= r"), ("CV", "best cutoff (ex post)"),
          ("holdout", "deployed"), ("holdout", "act when P >= r"), ("holdout", "best cutoff (ex post)")]
fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), sharex=True, sharey=True)
for ax, (period, policy) in zip(axes.ravel(), panels):
    p = cl[cl.period.str.startswith(period)]
    if policy == "deployed":
        sub = pd.concat([p[p.policy.eq("Quantlet 8 validation cutoff")],
                         p[p.policy.eq("act when P >= r") & p.series.eq("ANGEL exceedance")]])
        title = "deployed: Kumo at Q8 validation cutoff, ANGEL P ≥ r"
    else:
        sub, title = p[p.policy.eq(policy)], policy
    for name, g in sub.groupby("series", sort=False):
        ax.plot(g.r, g.value, label=name, **{"lw": 2, **CL_STYLE[name]})
    ax.axhline(0, color=INK2, lw=0.8); ax.axvline(0.06, color=INK2, lw=0.8, ls=":")
    ax.set_ylim(-0.6, 1); ax.set_title(f"{p.period.iloc[0]}\n{title}", loc="left", fontsize=9.5)
for ax in axes[-1]: ax.set_xlabel("cost-loss ratio r = C/L")
for ax in axes[:, 0]: ax.set_ylabel("relative economic value V(r)")
h, l = [], []
for ax in axes.ravel():
    for a, b in zip(*ax.get_legend_handles_labels()):
        if b not in l: h.append(a); l.append(b)
fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False)
fig.tight_layout(rect=(0, 0.05, 1, 1)); plt.show()
cl[cl.r.isin([0.03, 0.06, 0.1, 0.2])].pivot_table(index=["period", "policy", "series"], columns="r", values="value").round(3)
""")

md(r"""
## 8. Holdout 2025-01-15 → 2026-05-05 (5 events)

Forecasters scored on the holdout (ANGEL: 6 seeds of the paper models, trained once on pre-holdout data). B1/B2/B4 =
cutoff matched to 1 / 2 / 4 false-alert episodes per month on the holdout itself (equal burden, ex post);
$P\ge0.1$ is the untuned rule. Brier/BSS on the onset target and on the uncensored breach target ($\lvert d\rvert\ge15$
at some point 2-24 h ahead).
""")
code(r"""
ho = pd.read_csv(HOLDOUT / "holdout_exceedance_results.csv")
keep = ["|d| now", "ARIMA", "GARCH-t", "TiDE (NF)", "TimeXer (NF)", "naive (RW)", "ANGEL_full (seed mean)",
        "ANGEL_no_liq_shape (seed mean)", "ANGEL_price_only (seed mean)"]
cols = ["auc", "auprc", "brier_onset", "bss_onset", "bss_breach", "B2_detected", "B2_fa_pm", "B2_median_lead",
        "B2_V0.1", "p>=0.1_detected", "p>=0.1_fa_pm", "p>=0.1_median_lead", "p>=0.1_breakeven", "p>=0.1_V0.1",
        "p>=0.2_detected"]
ho.set_index("score").loc[keep, cols].round(3)
""")

md(r"""
## 9. Which events are caught? (NP policy, CV)

Lead time in hours of the first timely alert; blank = missed. ANGEL rows are single runs (first seed).
""")
code(r"""
ev = pd.read_csv(REPORT / "cv_event_outcomes.csv", parse_dates=["event_time"])
pick = {"ANGEL full": "fc_full_seed1233_ANGEL_fc_exceedance_alpha_0.1",
        "ANGEL core": "fc_core_seed1233_ANGEL_fc_exceedance_alpha_0.1",
        "ANGEL price-only": "fc_price_only_seed1233_ANGEL_fc_exceedance_alpha_0.1",
        "GARCH-t": "bench_garch_t_seed1_GARCH_t_fc_exceedance_alpha_0.1",
        "ARIMA": "bench_arima_seed1_ARIMA_fc_exceedance_alpha_0.1",
        "Kumo price-bin (Q8)": "recent_price_seed1233_kumo_tabular_alpha_1.0",
        "Kumo all-rows (Q8)": "all_seed1233_kumo_tabular_alpha_1.0",
        "|d| now": "baseline_naive_abs_depeg_alpha_0.1"}
sub = ev[ev.run_name.isin(pick.values())].assign(model=lambda d: d.run_name.map({v: k for k, v in pick.items()}))
lead = sub.pivot_table(index="event_time", columns="model", values="lead_hours", dropna=False)[list(pick)]
det = sub.pivot_table(index="event_time", columns="model", values="detected")[list(pick)]
fig, ax = plt.subplots(figsize=(10, 7))
ax.imshow(det.T.to_numpy(), cmap=plt.matplotlib.colors.ListedColormap([SURFACE, "#9ec5f0"]), aspect="auto")
for i, m in enumerate(lead.columns):
    for j, t in enumerate(lead.index):
        v = lead.loc[t, m]
        if np.isfinite(v): ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color=INK)
ax.set_yticks(range(len(lead.columns)), lead.columns)
ax.set_xticks(range(len(lead.index)), [t.strftime("%m-%d") for t in lead.index], rotation=90, fontsize=8)
ax.grid(False); ax.set_title("Events caught (shaded) and lead time in hours, 2024 CV", loc="left")
ax.text(1.0, -0.02, "", transform=ax.transAxes)
fig.tight_layout(); fig.savefig(FIG / "event_detection_matrix.png", dpi=150); plt.show()
det.sum().astype(int).rename("caught").to_frame().T
""")

md("## 10. MLflow runs (`ts-classifier`)")
code(r"""
try:
    from dotenv import load_dotenv
    import mlflow
    load_dotenv(REPO / ".env")
    client = mlflow.MlflowClient(os.environ["MLFLOW_TRACKING_URI"])
    exp = client.get_experiment_by_name("ts-classifier")
    rs = client.search_runs([exp.experiment_id], f"tags.local_experiment = '{EXPERIMENT}'", max_results=1000)
    display(pd.DataFrame([{"run": r.info.run_name, "run_id": r.info.run_id, "status": r.info.status,
                           "recall": r.data.metrics.get("cv_event_recall"),
                           "V(0.1)": r.data.metrics.get("cv_value_r0p1")} for r in rs]).sort_values("run"))
except Exception as e:   # the ML kernel has no dotenv/mlflow: run this cell from the GPU env
    print(f"MLflow not reachable from this kernel: {e!r}")
""")

md("## 11. Findings\n\n" + open(__file__.replace("build_earlywarning_notebook.py", "earlywarning_findings.md")).read())

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "ML-kernel", "language": "python", "name": "ml-kernel"}
nbf.write(nb, "earlywarning_cv_vs_quantlet8.ipynb")
print("written", len(cells), "cells")
