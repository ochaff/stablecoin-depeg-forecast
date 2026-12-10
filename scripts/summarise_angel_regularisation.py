"""Seed-stability summary for the ANGEL regularisation ablation (vs the time-safe reference-hyper-parameter runs)."""
import glob
import pandas as pd

BASE = "lightning_logs/earlywarning_pool_15bps_timesafe_2026-11-20"
REG = "lightning_logs/earlywarning_angel_reg_timesafe_2026-11-20"
rows = []
for exp, variant_of in ((BASE, lambda r: "reference"), (REG, lambda r: r.split("_seed")[0].split("_", 2)[2])):
    s = pd.read_csv(f"{exp}/report_np_fpr0.08/cv_summary.csv")
    s = s[s.model_name.eq("ANGEL_fc_exceedance") & s.feature_set.isin(["core", "full"])].copy()
    s["variant"] = s.run_name.map(variant_of)
    fm = []
    for d in s.run_dir:
        f = pd.read_csv(f"{d}/artifacts/cv/fold_metrics.csv")
        fm.append(dict(run_dir=d, val_loss=f.best_val_loss.mean(), epochs=f.epochs_run.mean(),
                       n_params=f.n_params.iloc[0] if "n_params" in f else 1.3e6))
    rows.append(s.merge(pd.DataFrame(fm), on="run_dir"))
d = pd.concat(rows)
tf = pd.read_csv("figs/earlywarning_cv/threshold_free_cv_seeds.csv")
tf = tf[tf.model.str.endswith("[timesafe]")]
d = d.merge(tf[["run", "q-sweep AUVC_0.5", "q-sweep pAUC_6", "Pcal>=0.1 V0.1"]].rename(columns={"run": "run_name"}),
            on="run_name", how="left")
cols = {"cv_events_detected": "caught", "cv_value_r0p1": "V(0.1)", "q-sweep AUVC_0.5": "AUVC",
        "q-sweep pAUC_6": "pAUC6", "Pcal>=0.1 V0.1": "Pcal V(0.1)", "cv_auc_mean": "AUC", "val_loss": "val_loss"}
g = d.groupby(["feature_set", "variant"])
out = g[list(cols)].agg(["mean", "std"]).round(3)
out.columns = [f"{cols[a]} {b}" for a, b in out.columns]
out["epochs"] = g.epochs.mean().round(1); out["n_params"] = g.n_params.first(); out["n"] = g.size()
order = {"reference": 0, "opt": 1, "opt_small": 2, "opt_small_sel": 3}
out = out.sort_index(key=lambda i: i.map(lambda v: order.get(v, v)))
pd.set_option("display.width", 250)
print(out.to_string())
out.to_csv(f"{REG}/seed_stability_summary.csv")
print(f"written {REG}/seed_stability_summary.csv")
