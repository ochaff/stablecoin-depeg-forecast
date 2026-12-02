# Paper tables and figures: where they are

Paths are relative to the parent folder that holds both repositories:
- `onchain-insights/` (`S12` = `onchain-insights/12. Evaluation of Probabilistic Forecasts`)
- `stablecoin-depeg-forecast/` (this repository; `SL` = `stablecoin-depeg-forecast/slides`, the folder of this file)

The model is called **SCQF** (formerly ANGEL) in every table listed here.

## Seeds

| Part | Seeds |
|---|---|
| Forecast evaluation (Section 5.2: benchmark, DM, VaR/ES, calibration figure) | 6 per trained model: SCQF = the six full-model ablation runs (MLflow 3603, seeds 1000, 1001, 1010, 1011, 1101, 1111; rerun 2026-11-30, run ids in `SL/data/ablation/run_manifest.csv`); TiDE and TimeXer (spline + GPD head) = seeds 1, 7, 42, 100, 1233, 2026. GARCH, ARIMA, Naive: deterministic, 1 run |
| Ablation | 6 matched seeds per variant (same seeds as above) |
| Early-warning comparison | 3 per trained model (SCQF holdout: 1000, 1001, 1010, the three lowest of the six; the 6-seed holdout WA-NBC is 0.335 (0.294 without the event-state mask) and belongs in a footnote) |

## Forecast evaluation (Section 5.2)

| Paper table / figure | File (LaTeX unless stated) | Data | Generator |
|---|---|---|---|
| Benchmark, all horizons (`tab:benchmark`) | `S12/benchmark_tables/seed_benchmark/benchmark_distributional_all_horizons.tex` | `.csv`, SD over seeds in `_sd.csv`, improvements in `benchmark_distributional_improvements_all_horizons.csv` | `S12/tables/table_seed_benchmark.py` |
| Benchmark at h = 1, 12, 24 | `.../seed_benchmark/benchmark_distributional_{h1,h12,h24}.tex` | same pattern | same |
| Pairwise DM tests (24 h and pooled 1-24 h) | `.../seed_benchmark/section_529_pairwise_dm_seed_bootstrap_SCQF_{24h,1_24h}.tex` | `.csv` | same |
| VaR / ES backtests per seed (`tab:var_es_backtests_seeds`) | `S12/benchmark_tables/var_es_backtests/var_es_backtests_seed_summary.tex` | `var_es_backtests_seed_summary.csv`, every seed in `var_es_backtests_per_seed.csv` | `S12/tables/table_var_es_seed_backtests.py` |
| PIT / VaR / ES calibration figure | `S12/PIT_VAR_ES_calibration_seeds.{png,pdf}` (replaces `PIT_VAR_ES_calibration.png`) | `S12/benchmark_tables/var_es_backtests/pit_var_es_seed_bands.csv` | `S12/tables/figure_pit_var_es_seeds.py` |

Three-seed versions (SCQF 1000/1001/1010; TiDE/TimeXer 1/7/42), kept for reference (`var_es_backtests/*_3seeds.*` and
the `_3seeds` figure were regenerated with the rerun SCQF seeds; `seed_benchmark_3seeds/` was not, as its three seeds
moved by at most 0.0004 in CRPS): `S12/benchmark_tables/seed_benchmark_3seeds/`,
`var_es_backtests/*_3seeds.*`, `S12/PIT_VAR_ES_calibration_seeds_3seeds.{png,pdf}`.
Old single-run tables (superseded, do not cite): `S12/benchmark_tables/full_benchmark/`, `dm_tests/`,
`var_es_backtests/var_es_backtests_24h_comparison.tex`, `angel_var_es_backtests.tex`.

Key six-seed numbers (all horizons, seed means; full-model reruns of 2026-11-30): SCQF CRPS 0.8264, twCRPS 0.0688;
best benchmark TimeXer 1.0279 / 0.0858. SCQF vs TimeXer: CRPS -19.6%, twCRPS -19.7%, QL 1% -29.4%, QL 99% -36.1%.
SCQF vs GARCH (1-24 h): CRPS -62.7%, twCRPS -35.1%. Every DM comparison is significant (24 h twCRPS vs GARCH is the
weakest: p = 0.023, CI [-0.037, -0.001]; 24 h twCRPS vs TiDE: 28/36 seed pairs significant). Exceptions to "SCQF best
everywhere": TiDE has the lowest QL 1% and QL 99% at h = 1; TimeXer the lowest lower-tail twCRPS at h = 24.
Before the rerun: CRPS 0.8253, twCRPS 0.0687.

VaR / ES (six seeds): SCQF is not rejected at 0.5% for nearly all seeds; the 12 h lower tail at 1% is under-covered for
every seed (17-21 breaches vs 9.5 expected; VaR rejected for 6/6, ES for 4/6); at 24 h / 1% one of six seeds is
rejected per tail (VaR). TiDE and GARCH are
rejected in every cell, TimeXer in most (strong seed dependence: 5-90 breaches at 12 h / 0.5% lower).

## Ablation

| Paper table | File | Data | Generator |
|---|---|---|---|
| SCQF ablation (`tab:scqf_ablation`): A. forecast losses, B. holdout early warning | `SL/tables/scqf_ablation.tex` | `SL/data/ablation/scqf_ablation_table.csv`, per seed `scqf_ablation_early_warning_seeds.csv` | `SL/compute_ablation_table.py` (early-warning inputs from `SL/compute_ablation_ew.py`) |
| Ablations in calm vs stressed origins (`tab:scqf_ablation_stress`) and figure | `SL/tables/scqf_ablation_stress.tex`; figure `SL/figures/scqf_ablation_stress.{png,pdf}` | `SL/data/ablation/scqf_ablation_stress.csv` (all six metrics; calm / stressed / all origins; CIs; seeds worse than full) | `SL/compute_ablation_stress.py` |

Variants (six seeds each, MLflow experiment 3603, listed in `SL/data/ablation/run_manifest.csv`): three groups —
*Probabilistic head*: CRPS loss only, no GPD tails, Gaussian output;
*Architecture*: no sparsity (dense attention), patch encoder (non-overlapping 12 h patches + 2-layer self-attention, no TCN);
*Feature set*: core features, no liquidity shape, price only.
Core features keeps the Uniswap v3 liquidity-curve block and the peg deviation (63 of 98 inputs;
`preprocessed_datasets/dataset_alpha_0.1_core.parquet`, the `core` preset of `early_warning/cv.py`); no liquidity
shape removes 59 of those 63 columns (it keeps `tvlUSD_100/500`, `swap_size_imbalance`, `depeg_bps`), so the two
are near-complements.

Training settings (from the hyper-parameters stored in the run checkpoints; `scripts/run_ablations.sh` reproduces
them): batch 20 and `n_cheb` 5 for the full model and every variant, except batch 200 for no sparsity, no liquidity
shape and price only. The command lines in `ablations.out` (batch 15, `n_cheb` 6) do not describe these runs.
The full-model runs were rerun on 2026-11-30 with these settings (run ids `4bb6672d` 1011, `7fb8ff9b` 1101,
`8e4ad0a1` 1001, `37260ec2` 1111, `1a3b8dd5` 1000, `70ca1032` 1010) and replace the earlier six (`8318c982`,
`66c62a85`, `ed7cbb7b`, `8607d400`, `9b530a5c`, `19b62fe7`, still in MLflow under the same run names). Five seeds
reproduce the earlier runs to within 0.0004 in CRPS; seed 1101 does not (0.8231 -> 0.8295): training is not
deterministic on the GPU and early stopping can pick a different epoch. Because the full model is the reference,
every percentage, interval and "seeds below full" count of the ablation and stress tables was recomputed; the
holdout exceedance probabilities `ANGEL_full_seed_*` in `lightning_logs/holdout_exceedance_eval/scores.parquet`
(also used by the holdout SCQF row of `tab:wanbc`) were replaced. `cv_forecaster_exceedance.py --reference_run`
still points to the earlier seed-1000 run (hyper-parameters only; identical settings).
Core features uses the runs pinned in `SL/compute_ablation_core.py` (`3e49afc3`, `898fc9b9`, `58fa8f60`, `19eca16f`,
`50be42f5`, `1ca0945d`); a later repeat under the same run names with batch 15 / `n_cheb` 6 is not used.

Rebuild after adding or changing a variant: `ANGEL_ablation_analysis.ipynb` (or, for core only,
`SL/compute_ablation_core.py`) -> `SL/compute_ablation_ew.py` -> `SL/compute_ablation_table.py`,
`SL/compute_ablation_stress.py`, `SL/compute_value_curves.py`.

Key numbers, core features vs full (% change, 95% joint interval): CRPS -0.2 [-0.8, 0.4], twCRPS -0.8 [-3.0, 1.2],
QL 1% +0.4 [-4.1, 5.1], QL 99% -0.5 [-4.4, 3.8]; stressed origins QL 1% / QL 99% -7.4 / -4.4 (intervals include 0);
holdout WA-NBC simple 0.327 (full 0.335), AUC 0.810 (full 0.803), full and core catch 3 of 5 events on every seed.
No liquidity shape: CRPS +2.5 [1.5, 3.5], QL 1% +10.8 [4.5, 18.4], QL 99% +10.8 [2.5, 17.4]; stressed origins
QL 1% +15.3, QL 99% +28.0 (significant); WA-NBC 0.219 (price only 0.219, no sparsity 0.205). Price only: QL 1%
+17.6, QL 99% +7.0 [0.9, 12.7] (significant since the rerun). Gaussian output's CRPS +0.4 is no longer significant.
Patch encoder vs full (% change, 95% joint interval): CRPS +0.7 [-0.6, 2.0], twCRPS +0.5 [-2.1, 3.7], QL 1% -4.0
[-10.8, 3.7], QL 99% +3.6 [-1.3, 9.1]; no metric significant. Holdout WA-NBC LP 0.293 (full 0.422, 6/6 seeds worse),
AUC 0.844 (full 0.788) — better discrimination but substantially worse decision value; mean AUVC 0.167 vs 0.212.
Seed sensitivity: CRPS SD 0.0071 vs 0.0019 (full, 3.8×); twCRPS SD 0.000593 vs 0.000547 (comparable). The
sensitivity is concentrated in the CRPS body and in decision metrics: AUVC SD 0.044 vs 0.027 (full), WA-NBC LP SD
0.070 vs 0.020 — roughly 3–4× on holdout value, suggesting the patch encoder's attention heads are more sensitive to
random initialisation in the stress-regime tail than the dilated TCN.
Patch encoder run ids: `0505d547` 1011, `db76c494` 1101, `35a789bf` 1001, `021de2a4` 1111, `de1559e0` 1000, `0a3ef776` 1010.
Panel B uses the event-state mask (see the early-warning section); without it (`ablation_policy_grid_unmasked.csv`,
`auc_unmasked` in `ablation_ranking.csv`) full is 0.294.

Early warning in the ablation table is evaluated on the holdout only (5 eligible events); the CV folds were not
rerun for the ablation variants. Exception: the CV pool experiment (`lightning_logs/earlywarning_pool_15bps_2026-11-19`)
has core-feature runs with the full-model settings (`fc_core_seed{1233,7,42}`). Scored like the paper's CV row,
CV WA-NBC simple is 0.328 [0.279, 0.378] for core vs 0.322 [0.280, 0.354] for full, and 0.341 [0.325, 0.364] for
price only (`fc_price_only_seed{1233,7,42}`, batch 20, not 200 as in the holdout ablation). These three are without the
event-state mask and are not in a paper table.

The manuscript currently contains an older hand-edited version (`tab:ablation`); a standalone copy is in
`stablecoin-depeg-forecast/comparison_nn_vs_arima/angel_ablation_study/ablation_table_manuscript.tex`. Use
`SL/tables/scqf_ablation.tex` instead. The older calm/stressed table without intervals
(`angel_ablation_study/stress_vs_calm.tex`) is superseded by `SL/tables/scqf_ablation_stress.tex`.
The working generated table with 3 sub-groups (probabilistic head / architecture / feature set) and patch encoder is
`stablecoin-depeg-forecast/comparison_nn_vs_arima/angel_ablation_study/ablation_paper_table.tex`; generator is
`stablecoin-depeg-forecast/tables/angel_ablation_paper_table.py`. Underlying data for patch encoder:
`horizon_metrics.csv`, `summary_long.csv`, `test_loss_paths.parquet`, `loss_path_block_bootstrap.csv`,
`early_warning/ablation_ew_seeds.csv` updated 2026-12-02 by `add_patch_encoder.py`.

## Early warning: value and WA-NBC

| Paper table / figure | File | Data | Generator |
|---|---|---|---|
| WA-NBC of every model, CV and holdout (`tab:wanbc`) | `SL/tables/wanbc.tex` | `SL/data/paper/wanbc.csv` (also LP prior, V(0.1), seed ranges) | `SL/compute_value_curves.py` |
| Value curves (standard and lead-time-aware), for plotting | n/a (figure to be drawn) | `SL/data/paper/value_curves.csv` (every run), `value_curves_summary.csv` (mean / min / max over seeds) | same |
| Cost-loss prior (weights of WA-NBC) | n/a | `SL/data/simple_cost_loss_weights.csv` | `SL/compute_simple_cost_loss_prior.py` |

Upstream of these: `SL/compute_results.py` (`cv`, `holdout`, `policy` stages) and `SL/compute_calibrated.py`
(`SL/data/calibrated_policy_grid.csv`). Rebuild order: `compute_results.py {cv,holdout,policy}` ->
`compute_calibrated.py` -> `compute_ablation_ew.py` -> `compute_value_curves.py`, `compute_ablation_table.py`
(about 10 min in total).

**Event-state mask (all early-warning numbers since 2026-11-30).** For every model, and for the ablation variants,
no alert is issued at an hour where |d| >= 15 bp at any hour in [t-23, t]. The paper's argument: the task is to warn
of new onsets (the exit decision); during an event and its 24 h reset window the breach is public and a further
breach would not be a new onset. The rule uses only past prices and has no fitted parameter (a fitted version,
logit p = logit s + b * recent, gave b of about -4 to -10, i.e. the same rule, and did worse on the CV). It is applied
after calibration, in `policy_tallies` of `SL/compute_calibrated.py` (`MASK_HOURS = 24`, `recent_breach`). The
probability rule is unchanged: raw for the forecasters, Platt for the classifiers. Unmasked results, for an
appendix, are in `SL/data/calibrated_policy_grid_unmasked.csv`, `SL/data/ablation/ablation_policy_grid_unmasked.csv`
and `SL/data/paper/wanbc_unmasked.csv`; they equal the numbers before the change exactly. `calibrated_brier.csv` is
computed on the unmasked scores. The mask was chosen after seeing CV and holdout results; say so in the paper.
ARIMA (probability about 0.76 at every hour) drops from 0.000 to -0.136 / -0.163: unmasked it alerted constantly in a
single episode; the mask splits that episode into many.
`SL/data/cv_summary.csv`, `holdout_summary.csv`, `cv_policy_r0p1_*` and `holdout_policy_r0p1.csv` (from
`compute_results.py`, not in a paper table) and `simple_cost_loss_wanbc.csv` were not rerun and are unmasked.

Key numbers (WA-NBC, simple prior, holdout / CV; unmasked in brackets): SCQF 0.354 / 0.418 (0.314 / 0.322),
Kumo 0.095 / 0.103, TimeXer 0.043 / 0.233, GARCH-t 0.031 / 0.281, TiDE 0.020 / 0.115, XGBoost -0.009 / 0.080,
CatBoost -0.035 / 0.085, TabICL -0.049 / 0.035, LightGBM -0.089 / 0.022, random forest -0.092 / 0.073,
ARIMA -0.163 / -0.136, SCQF classifier (CV only) 0.008.

## Not covered here

LP vault backtest tables (`14. LP vault backtest/paper/generated/`, from `paper_tables.py`) and the early-warning
classifier CV tables of Section 8 (e.g. `tab:cv_model_alpha_results`, `tab:ablation_15_kumo_tabular`) were not changed
in this update.
