#!/usr/bin/env python
"""Stage and CPU-validate the three-file AMMonitor ANGEL release bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightning
import numpy as np
import pandas as pd
import torch
from models.ANGEL import ANGEL_forecast


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iso_utc(timestamp) -> str:
    value = pd.Timestamp(timestamp)
    if value.tzinfo is None:
        value = value.tz_localize("UTC")
    else:
        value = value.tz_convert("UTC")
    return value.isoformat().replace("+00:00", "Z")


def commit_sha() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def source_file_hashes() -> dict[str, str]:
    paths = [
        "utils/build_dataset.py", "main_lightning.py", "data_loader/Datasets.py",
        "data_loader/DataModules.py", "models/ANGEL.py", "models/common.py",
        "models/custom.py",
    ]
    return {name: sha256(ROOT / name) for name in paths}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--preprocessing", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--seq-len", type=int, default=168)
    parser.add_argument("--pred-len", type=int, default=24)
    parser.add_argument("--alpha", type=float, default=0.1)
    args = parser.parse_args()

    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Bundle output already exists: {out}")
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "angel.ckpt"
    preprocessing = out / "angel_preprocessing.npz"
    manifest_path = out / "ammonitor-angel.json"
    shutil.copy2(args.checkpoint, checkpoint)
    shutil.copy2(args.preprocessing, preprocessing)

    frame = pd.read_parquet(args.dataset).sort_index()
    target_name = "depeg_bps"
    if target_name not in frame.columns:
        raise ValueError(f"Dataset has no target column {target_name!r}")
    ordered_columns = [c for c in frame.columns if c != target_name] + [target_name]
    if len(frame) < args.seq_len or frame[ordered_columns].isna().any().any():
        raise ValueError("Reference data is too short or contains unfilled values")

    try:
        model = ANGEL_forecast.load_from_checkpoint(str(checkpoint), map_location="cpu")
    except Exception as exc:
        raise RuntimeError("Could not load packaged checkpoint on CPU") from exc
    metadata = getattr(model, "var_names", None)
    if metadata is None or list(metadata) != ordered_columns[:-1]:
        raise ValueError("Checkpoint feature metadata does not match ordered dataset columns")
    if getattr(model, "target_name", None) != target_name:
        raise ValueError("Checkpoint target metadata does not match the dataset")
    if int(model.hparams.seq_len) != args.seq_len or int(model.hparams.pred_len) != args.pred_len:
        raise ValueError("Checkpoint sequence length/horizon differs from bundle settings")

    # Save a compact input/output reference fixture in the preprocessing NPZ.
    # It is small (one 168-hour window) and lets the dashboard smoke-check the
    # exact packaged weights without including any raw training dataset.
    x = frame[ordered_columns].iloc[-args.seq_len :].to_numpy(dtype=np.float32)
    model = model.cpu().eval()
    with torch.inference_mode():
        reference_output = model.model(torch.from_numpy(x[None, ...])).cpu().numpy()
    if not np.isfinite(reference_output).all():
        raise ValueError("CPU reference inference produced non-finite values")
    with np.load(preprocessing, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["reference_input"] = x
    arrays["reference_raw_output"] = reference_output
    np.savez_compressed(preprocessing, **arrays)

    # Reload after fixture write and validate the exact released checkpoint on CPU.
    reloaded = ANGEL_forecast.load_from_checkpoint(str(checkpoint), map_location="cpu").cpu().eval()
    with torch.inference_mode():
        checked_output = reloaded.model(torch.from_numpy(arrays["reference_input"][None, ...])).cpu().numpy()
    if not np.allclose(checked_output, arrays["reference_raw_output"], rtol=1e-6, atol=1e-7):
        raise ValueError("Packaged CPU inference does not match reference fixture")

    with np.load(preprocessing, allow_pickle=False) as archive:
        prep_metadata = json.loads(str(archive["liquidity_metadata_json"].item()))
        liquidity_keys = [
            "liquidity_tick_grid", "liquidity_x_grid", "liquidity_weights",
            "liquidity_basis", "liquidity_centering_curve", "liquidity_projection",
        ]
        if any(key not in archive for key in liquidity_keys):
            raise ValueError("Preprocessing archive is missing frozen liquidity projection data")

    config = {
        "builder": "utils.build_dataset.build_dataset",
        "inputs": {
            "uniswap_metrics": "feeTier 100 and 500 hourly pool metrics; final possibly incomplete row excluded",
            "aave": True, "aave_liquidations": True, "curve_3pool": True,
            "eth_price_and_indicators": True, "btc_price_and_indicators": True,
            "usd_index_and_indicators": True, "fear_greed": True,
            "gegenbauer_liquidity": True, "swap_size": True,
            "liquidity_ownership": True,
        },
        "transformations": {
            "target": "depeg_bps from Uniswap feeTier 100; raw bps",
            "base_cleanup": "replace +/- infinity with NaN; forward-fill; cast float32",
            "timestamps": "UTC hourly indices",
            "price_indicators": {
                "SMA_hours": 1200, "EMA_hours": 4800,
                "RSI_hours": 24, "ATR_hours": 24, "volatility_hours": 168,
                "annualization_hours": 8760,
            },
            "gegenbauer": {
                "source": "hourly_liquidity_full.parquet",
                "curve": "sum active liquidity by timestamp and tickLower/50, clip normalized ticks to [-1,1], log1p",
                "degree": 7, "rolling_window_hours": 24,
                "fitted_terms": "grid, weighted normalized basis, centering curve, and weighted ridge projection stored in NPZ",
            },
            "aave_version_selection": "choose v2/v3 metrics with greater supplied USD TVL per token",
            "liquidity_ownership": "24h gauge share/rolling concentration metrics and current-position age/width aggregates",
            "missing_values": "source-specific joins and fills as implemented by the recorded source commit; final forward-fill",
            "input_scaling": "no fitted tabular scaler; ANGEL RevIN configuration and learned affine weights are in checkpoint",
        },
    }
    manifest = {
        "schema_version": 1,
        "model": "ANGEL",
        "version": args.version,
        "checkpoint_asset": checkpoint.name,
        "checkpoint_sha256": sha256(checkpoint),
        "preprocessing_asset": preprocessing.name,
        "preprocessing_sha256": sha256(preprocessing),
        "input_columns": ordered_columns,
        "target": {
            "name": target_name,
            "units": "basis_points",
            "transformation": "raw depeg_bps; no log-price transformation",
        },
        "alpha": args.alpha,
        "sequence_length": args.seq_len,
        "forecast_horizon": args.pred_len,
        "training_data_start_utc": iso_utc(frame.index.min()),
        "training_data_end_utc": iso_utc(frame.index.max()),
        "preprocessing_fitting_cutoff_utc": prep_metadata["fitting_cutoff_utc"],
        "source_git_commit": commit_sha(),
        "source_files_sha256": source_file_hashes(),
        "runtime_versions": {
            "python": sys.version.split()[0],
            "pytorch": torch.__version__,
            "lightning": lightning.__version__,
        },
        "preprocessing": {
            "artifact_contains": liquidity_keys + [
                "reference_input", "reference_raw_output",
            ],
            "fitted_liquidity_transform": prep_metadata,
            "fitted_scalers": None,
            "imputation": "replace +/- infinity with NaN, then forward-fill; no fitted-value imputer",
            "feature_engineering": config,
            "feature_builder": "utils.build_dataset.build_dataset from source_git_commit; source_files_sha256 pins the implementation files",
            "reference_fixture": {
                "input_key": "reference_input",
                "output_key": "reference_raw_output",
                "input_shape": list(x.shape),
                "output_shape": list(reference_output.shape),
                "check": "CPU ANGEL raw model output; np.allclose(rtol=1e-6, atol=1e-7)",
            },
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Staged and CPU-validated bundle in {out}")


if __name__ == "__main__":
    main()
