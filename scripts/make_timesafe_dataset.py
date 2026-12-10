"""Time-safe copy of a preprocessed dataset: re-centre the Gegenbauer liquidity-curve features on training hours only.

The Gegenbauer scores subtract a time-mean log-liquidity curve before projection. ``utils.build_dataset`` fits that
curve on the first ``train_pct`` (70 %) of hours, which for ``dataset_alpha_0.1_full.parquet`` ends near the 2025
holdout start and therefore covers every 2024 CV validation/test hour. This script keeps every other column of the
source dataset unchanged and recomputes only the Gegenbauer-derived columns (coefficients, energy features and their
24 h indicators) with the centring fitted on hours <= ``--fit_end``.

Before writing, it checks that the default centring reproduces the source columns, so the only difference between
the two files is the centring window.

    python scripts/make_timesafe_dataset.py --alpha 0.1 --fit_end "2023-05-27 23:00:00+00:00"

``--target_alpha`` recomputes the block with a different Gegenbauer alpha on top of the same source (all other columns
identical, Gegenbauer coefficient columns renamed), so alpha can be tuned without rebuilding the whole dataset:

    python scripts/make_timesafe_dataset.py --alpha 0.1 --target_alpha 0.5 --fit_end "2023-05-27 23:00:00+00:00"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils.build_dataset import decomp_logL_curve, gegenbauer_energy_features, gegenbauer_timeseries_features


def gegen_block(base, alpha, win=24, **kw):
    """Recompute the Gegenbauer-derived columns on ``base``'s index exactly as ``build_dataset`` does (including the
    ``win``-hour warm-up that ``gegenbauer_timeseries_features`` drops)."""
    scores = decomp_logL_curve(alpha, **kw)
    grid = pd.date_range(base.index[0] - pd.Timedelta(hours=win), base.index[-1], freq="h")
    feats = scores.reindex(grid, method="ffill").ffill()
    feats = gegenbauer_timeseries_features(gegenbauer_energy_features(feats, alpha=alpha), alpha=alpha, win=win)
    return feats.reindex(base.index)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--source", default=None, help="default preprocessed_datasets/dataset_alpha_<alpha>_full.parquet")
    p.add_argument("--fit_end", required=True, help="last UTC hour used to fit the centring curve")
    p.add_argument("--target_alpha", type=float, default=None,
                   help="Gegenbauer alpha of the output (default: --alpha, the source's alpha)")
    p.add_argument("--output", default=None, help="default <source stem>_timesafe.parquet")
    a = p.parse_args()
    src = Path(a.source or f"preprocessed_datasets/dataset_alpha_{a.alpha}_full.parquet")
    tgt = a.alpha if a.target_alpha is None else a.target_alpha
    default_out = (src.with_name(src.stem + "_timesafe.parquet") if tgt == a.alpha else
                   src.with_name(src.stem.replace(f"alpha_{a.alpha}", f"alpha_{tgt:g}") + "_timesafe.parquet"))
    out = Path(a.output or default_out)
    base = pd.read_parquet(src)

    reference = gegen_block(base, a.alpha, train_pct=0.70)
    gcols = [c for c in base.columns if c.startswith(("Gegenbauer_", "E_")) or "_ratio" in c]
    # the source is stored in float32: compare relative to the column scale
    diff = ((reference[gcols] - base[gcols]).abs() / (base[gcols].abs() + 1.0)).max().max()
    print(f"{len(gcols)} Gegenbauer-derived columns; default centring reproduces the source "
          f"(max relative difference {diff:.1e}, float32 storage)")
    if not diff < 1e-4:
        raise SystemExit("default centring does not reproduce the source dataset; refusing to write")

    safe = gegen_block(base, tgt, fit_end=a.fit_end,
                       preprocessing_artifact_path=str(out.with_suffix(".gegen_preprocessing.npz")))
    rename = {c: c.replace(f"Gegenbauer_{a.alpha}_", f"Gegenbauer_{tgt}_") for c in gcols}
    result = base.copy()
    result[gcols] = safe[[rename[c] for c in gcols]].to_numpy().astype(base[gcols].dtypes.iloc[0])
    other = [c for c in base.columns if c not in gcols]
    assert result[other].equals(base[other])
    if not np.isfinite(result[gcols].to_numpy(float)).all():
        print(f"warning: {int((~np.isfinite(result[gcols].to_numpy(float))).sum())} non-finite Gegenbauer values")
    result = result.rename(columns=rename)
    gcols = [rename[c] for c in gcols]
    result.to_parquet(out)
    meta = {"source": str(src), "source_alpha": a.alpha, "alpha": tgt, "gegen_fit_end": a.fit_end, "recomputed_columns": gcols,
            "max_abs_change": {n: float(np.nanmax(np.abs(result[n] - base[o]))) for o, n in rename.items()}}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"written {out} ({len(result)} rows, {result.shape[1]} columns)")


if __name__ == "__main__":
    main()
