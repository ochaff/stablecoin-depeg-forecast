"""Add the core-features ablation (Uniswap v3 liquidity curve + peg deviation, 63 inputs) to the SCQF ablation study.

    .venv/bin/python slides/compute_ablation_core.py        # idempotent: replaces any earlier core_features rows

Runs: MLflow experiment 3603, ANGEL_core_features_seed_<seed> for the six ablation seeds, trained by
scripts/run_ablations.sh (VARIANTS=core_features) on preprocessed_datasets/dataset_alpha_0.1_core.parquet with the
settings of the full model (batch 20, n_cheb 5; checked against the hyper-parameters in their checkpoints). A later
repeat of these run names with batch 15 / n_cheb 6 exists in the experiment; it is NOT used, so the runs are pinned
by id below (MLflow name lookups that take the latest run per name would pick the repeat).

Updates, with the scoring functions of ANGEL_ablation_analysis.ipynb (tables/angel_ablation_analysis.py):
  comparison_nn_vs_arima/angel_ablation_study/  run_manifest.csv, run_metrics.csv, horizon_metrics.csv,
                                                test_loss_paths.parquet, summary_long.csv,
                                                loss_path_block_bootstrap.csv (blocks 24/168/336, 2000 reps, seed 2026;
                                                the draws do not depend on the variant set, so existing rows are unchanged)
  slides/data/ablation/                         run_manifest.csv, forecast_summary_long.csv, forecast_block_bootstrap.csv
  lightning_logs/holdout_exceedance_eval/scores.parquet   holdout exceedance probabilities ANGEL_core_features_seed_<s>
Then run compute_ablation_ew.py, compute_ablation_table.py, compute_ablation_stress.py and compute_value_curves.py.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tables")]
import angel_ablation_analysis as AA  # noqa: E402
from holdout_exceedance_eval import exceedance  # noqa: E402

VARIANT, MODEL = "core_features", "Core features"
RUNS = {1011: "3e49afc3d00c4dfd93b5ecc7354d7358", 1101: "898fc9b9a67e48a999e2958b85e7c3c7",
        1001: "58fa8f60d16a4aa7a1a25ec7ae9d15be", 1111: "19eca16f6f1749a09ea08cea1db2eecd",
        1000: "50be42f5fd2148ce8c817b8b27794545", 1010: "1ca0945d76ea48a689a18f0f90608fa9"}
STUDY = REPO / "comparison_nn_vs_arima/angel_ablation_study"
SLIDES = REPO / "slides/data/ablation"
SCORES = REPO / "lightning_logs/holdout_exceedance_eval/scores.parquet"
TW = dict(threshold_low=-10.0, threshold_high=10.0, smooth_h=1.0)


def main():
    assert set(RUNS) == set(AA.SEEDS) and VARIANT in AA.VARIANTS
    man = pd.read_csv(STUDY / "run_manifest.csv")
    man = man[man.variant.ne(VARIANT)]
    ref_path = man[(man.variant == "full") & (man.seed == AA.SEEDS[0])].path.iloc[0]
    _, _, reference = AA.score_artifact(ref_path, None, chunk_size=128, **TW)
    stressed = np.any((reference[0] < TW["threshold_low"]) | (reference[0] > TW["threshold_high"]), axis=1)

    run_rows, hor_rows, paths, cols = [], [], [], {}
    times = None
    for seed in AA.SEEDS:
        path = REPO / "3603" / RUNS[seed] / "preds_test_set.pkl"
        overall, per_h, _, cutoff, origin = AA.score_artifact(path, reference, chunk_size=128, return_path=True, **TW)
        run_rows.append({"variant": VARIANT, "seed": seed, "path": str(path), **overall})
        for metric, values in per_h.items():
            hor_rows += [{"variant": VARIANT, "seed": seed, "metric": metric, "horizon": h + 1, "value": v}
                         for h, v in enumerate(values)]
        f = pd.DataFrame(origin, columns=list(AA.METRICS))
        f.insert(0, "cutoff_idx", cutoff); f.insert(1, "stressed", stressed)
        f.insert(0, "seed", seed); f.insert(0, "variant", VARIANT)
        paths.append(f)
        A = pickle.load(open(path, "rb"))
        cols[f"ANGEL_{VARIANT}_seed_{seed}"] = exceedance(A["Q"], np.asarray(A["u_grid"]), 15, 2, 24)
        t = pd.DatetimeIndex(pd.to_datetime(A["cutoff_idx"], unit="us", utc=True))
        assert times is None or t.equals(times)
        times = t
        del A
        print(f"scored {VARIANT} seed {seed}: CRPS {overall['CRPS']:.4f}", flush=True)

    # ---- study folder (notebook outputs)
    new_man = pd.DataFrame([{"variant": VARIANT, "model": MODEL, "seed": s, "run_id": RUNS[s],
                             "path": str(REPO / "3603" / RUNS[s] / "preds_test_set.pkl")} for s in AA.SEEDS])
    pd.concat([man, new_man], ignore_index=True).to_csv(STUDY / "run_manifest.csv", index=False)
    rm = pd.read_csv(STUDY / "run_metrics.csv")
    rm = pd.concat([rm[rm.variant.ne(VARIANT)], pd.DataFrame(run_rows)], ignore_index=True)
    rm.to_csv(STUDY / "run_metrics.csv", index=False)
    hm = pd.read_csv(STUDY / "horizon_metrics.csv")
    pd.concat([hm[hm.variant.ne(VARIANT)], pd.DataFrame(hor_rows)], ignore_index=True).to_csv(
        STUDY / "horizon_metrics.csv", index=False)
    lp = pd.read_parquet(STUDY / "test_loss_paths.parquet")
    old_stressed = lp[(lp.variant == "full") & (lp.seed == AA.SEEDS[0])].sort_values("cutoff_idx").stressed.to_numpy()
    assert np.array_equal(old_stressed, stressed)
    lp = pd.concat([lp[lp.variant.ne(VARIANT)], *paths], ignore_index=True)
    lp.to_parquet(STUDY / "test_loss_paths.parquet", index=False)
    summary = AA.summarize_runs(rm)
    summary.to_csv(STUDY / "summary_long.csv", index=False)
    old_bb = pd.read_csv(STUDY / "loss_path_block_bootstrap.csv")
    bb = pd.concat([AA.block_bootstrap_vs_full(lp, block_length=b, n_boot=2000, random_seed=2026)
                    for b in (24, 168, 336)], ignore_index=True)
    key = ["variant_b", "metric", "block_length"]
    chk = old_bb[old_bb.variant_b.ne(VARIANT)].merge(bb, on=key, suffixes=("_old", ""))
    assert len(chk) == len(old_bb[old_bb.variant_b.ne(VARIANT)])
    assert np.allclose(chk.joint_pct_ci95_low_old, chk.joint_pct_ci95_low, rtol=1e-10, atol=1e-12)
    bb.to_csv(STUDY / "loss_path_block_bootstrap.csv", index=False)

    # ---- slides copies (manifest with repository-relative paths, SCQF model names)
    sm = pd.read_csv(SLIDES / "run_manifest.csv")
    sm = sm[sm.variant.ne(VARIANT)]
    sm = pd.concat([sm, new_man.assign(path=[f"3603/{RUNS[s]}/preds_test_set.pkl" for s in AA.SEEDS])],
                   ignore_index=True)
    sm.to_csv(SLIDES / "run_manifest.csv", index=False)
    summary.to_csv(SLIDES / "forecast_summary_long.csv", index=False)
    bb.to_csv(SLIDES / "forecast_block_bootstrap.csv", index=False)

    # ---- holdout exceedance probabilities
    sc = pd.read_parquet(SCORES)
    assert len(sc) == len(times) and (sc.index == times).all()       # ns vs us resolution, same instants
    for c, v in cols.items():
        sc[c] = v
    sc.to_parquet(SCORES)
    print(summary[summary.variant.isin(["full", VARIANT])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
