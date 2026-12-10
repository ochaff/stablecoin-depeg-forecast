"""Copy of the paper dataset (dataset_alpha_0.1_full.parquet) with the Gegenbauer block recomputed at another alpha,
using the paper's own centring (first 70 % of liquidity-curve hours, as utils.build_dataset). Every other column is
unchanged, so an alpha sensitivity run differs from the reported model only in alpha.

    python scripts/make_alpha_dataset.py 0.3 0.5 0.75 1 2      # -> preprocessed_datasets/dataset_alpha_<a>_full_paperfit.parquet
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_timesafe_dataset import gegen_block  # noqa: E402

SRC, SRC_ALPHA = Path("preprocessed_datasets/dataset_alpha_0.1_full.parquet"), 0.1


def main(alphas):
    base = pd.read_parquet(SRC)
    gcols = [c for c in base.columns if c.startswith(("Gegenbauer_", "E_")) or "_ratio" in c]
    ref = gegen_block(base, SRC_ALPHA, train_pct=0.70)
    diff = ((ref[gcols] - base[gcols]).abs() / (base[gcols].abs() + 1.0)).max().max()
    print(f"{len(gcols)} Gegenbauer-derived columns; paper centring reproduces the source (max rel. diff {diff:.1e})")
    if not diff < 1e-4:
        raise SystemExit("centring does not reproduce the source dataset; refusing to write")
    other = [c for c in base.columns if c not in gcols]
    for tgt in alphas:
        out = SRC.with_name(f"dataset_alpha_{tgt:g}_full_paperfit.parquet")
        blk = gegen_block(base, tgt, train_pct=0.70)
        rename = {c: c.replace(f"Gegenbauer_{SRC_ALPHA}_", f"Gegenbauer_{tgt}_") for c in gcols}
        res = base.copy()
        res[gcols] = blk[[rename[c] for c in gcols]].to_numpy().astype(base[gcols].dtypes.iloc[0])
        assert res[other].equals(base[other])
        nonfinite = int((~np.isfinite(res[gcols].to_numpy(float))).sum())
        res = res.rename(columns=rename)
        res.to_parquet(out)
        out.with_suffix(".json").write_text(json.dumps(
            {"source": str(SRC), "source_alpha": SRC_ALPHA, "alpha": tgt, "centring": "train_pct=0.70 (as the source)",
             "recomputed_columns": [rename[c] for c in gcols], "non_finite": nonfinite}, indent=1))
        print(f"alpha {tgt:g}: written {out} {res.shape}, non-finite Gegenbauer values: {nonfinite}")


if __name__ == "__main__":
    main([float(a) for a in sys.argv[1:]])
