"""Forecast-quality table (CRPS, twCRPS, training loss, quantile losses) for ANGEL CV runs.

Reads ``artifacts/cv/fold_metrics.csv`` of every ``*_ANGEL_fc_exceedance_*`` run in the given experiments
(columns ``fc_{val,test}_*`` written by cv_forecaster_exceedance.py), averages over the 4 folds, then reports
mean and seed standard deviation per (feature set, variant). The variant is the run name without the seed.

    .venv/bin/python scripts/summarise_forecast_metrics.py earlywarning_angel_reg_fcmetrics_timesafe_2026-11-22
"""
import argparse
import re
from pathlib import Path

import pandas as pd

METRICS = ["loss", "crps", "twcrps", "ql_grid", "ql_0.01", "ql_0.05", "ql_0.5", "ql_0.95", "ql_0.99"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiments", nargs="+")
    p.add_argument("--log_dir", default="lightning_logs")
    p.add_argument("--output", default=None, help="CSV path (default: <first experiment>/forecast_metrics_summary.csv)")
    a = p.parse_args()
    rows = []
    for exp in a.experiments:
        for d in sorted(Path(a.log_dir, exp).glob("*_ANGEL_fc_exceedance_alpha_*")):
            f = d / "artifacts/cv/fold_metrics.csv"
            if not f.exists():
                continue
            fm = pd.read_csv(f)
            if "fc_val_loss" not in fm:
                continue
            name = d.name.split("_ANGEL_fc_exceedance")[0]
            m = re.match(r"(.*)_seed(\d+)$", name)
            variant, seed = (m.group(1), int(m.group(2))) if m else (name, -1)
            row = {"experiment": exp, "variant": variant, "seed": seed, "feature_set": fm.feature_set.iloc[0],
                   "n_params": fm.n_params.iloc[0] if "n_params" in fm else None,
                   "epochs": fm.epochs_run.mean()}
            for split in ("val", "test"):
                for k in METRICS:
                    row[f"{split} {k}"] = fm[f"fc_{split}_{k}"].mean()
            hist = d.parent / d.name / "artifacts/cv/training_history.csv"
            if hist.exists():
                h = pd.read_csv(hist)
                best = h.loc[h.groupby("fold").val_loss.idxmin()]
                row["best_epoch"] = best.epoch.mean()
                row["train_loss_at_best"] = best.train_loss.mean()
            rows.append(row)
    if not rows:
        raise SystemExit("no runs with forecast metrics found")
    d = pd.DataFrame(rows)
    cols = [c for c in d.columns if c.startswith(("val ", "test ")) or c in ("epochs", "best_epoch", "train_loss_at_best")]
    g = d.groupby(["feature_set", "variant"])
    mean, sd = g[cols].mean(), g[cols].std()
    out = mean.round(4).astype(str) + " ± " + sd.round(4).astype(str)
    out["n_seeds"] = g.size()
    out["n_params"] = g.n_params.first()
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 50)
    print(out[[c for c in out if c.startswith("val ")] + ["n_seeds", "n_params"]].to_string())
    print()
    print(out[[c for c in out if c.startswith("test ")] + ["epochs", "best_epoch", "train_loss_at_best"]
              if "best_epoch" in out else [c for c in out if c.startswith("test ")]].to_string())
    dst = Path(a.output or Path(a.log_dir, a.experiments[0], "forecast_metrics_summary.csv"))
    pd.concat({"mean": mean, "sd": sd}, axis=1).assign(n_seeds=g.size()).to_csv(dst)
    d.to_csv(dst.with_name(dst.stem + "_per_seed.csv"), index=False)
    print(f"\nwritten {dst}")


if __name__ == "__main__":
    main()
