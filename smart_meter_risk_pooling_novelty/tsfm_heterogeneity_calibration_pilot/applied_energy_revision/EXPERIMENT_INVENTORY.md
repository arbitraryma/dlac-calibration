# Experiment inventory (Applied Energy revision)

*12 December 2026. Revision workspace: `tsfm_heterogeneity_calibration_pilot/applied_energy_revision/`. Nothing
outside this folder is modified. The original manuscript (`final_validation/manuscript/`, commit cfc4f65), the
full-London manuscript (`full_london_validation/manuscript/`, commit b2860e9), all results, preregistration records
(commit 2080e93) and raw outputs on IBEX are kept unchanged.*

## 1. Git state at the start of the revision

- HEAD `b2860e9` (full-London validation, local, not pushed). It sits on top of `cfc4f65` (Applied Energy
  manuscript v1) and the final-validation commits `88795d6`, `90ea0ae`, `c47b0eb` and `4c286c4`.
- Uncommitted changes from other work exist in `pilots/`, `smart_meter_risk_pooling_novelty/scripts/`, `slurm/sboa`,
  `logs/` and `foundation_model_adaptive_combination_pilot/results/tables_full/`. They are not touched or committed
  here.
- IBEX jobs not started by this revision: job array `57765324` (`flv_A_cold2`, 9 tasks, running) is a parallel
  full-London cold-start rerun launched by the full-London session. Its results are **pending**. This revision does
  not report or wait for them.

## 2. Evidence tiers

| Tier | Data | Content | Status |
|---|---|---|---|
| Preregistered confirmatory | London 200 households (windows 0,1,3,4,5,7), Ausgrid 298–299 (0,1,2,4,5,7) | H1–H8; M14 primary; all calibration arms; 90/80/60 % | complete (phase 1 + final validation) |
| Post-confirmatory method selection | same cells | M12 (= DLAC) selected after seeing that pooling (M14) added nothing; H9 cold start | complete; disclosed |
| Held-out backbones | confirmatory cells | N-HiTS (F06), AV-P2, AV-P7; 3 N-HiTS seeds | complete |
| External validation | SSEN 300 LV feeders, 5 windows (amendment A1) | frozen protocol, rules E1–E6 | complete |
| Scalability validation | full London, 3,957–3,965 households, same 6 windows; Config A (persistence temperature, primary) and B (realised) | core and baseline arms, nested N, restricted re-scoring, compute | complete; cold start **not** completed (serial job cancelled); parallel rerun `57765324` pending |
| Added backbone (this revision) | London-200, Ausgrid, SSEN | PatchTST (F09), global channel-independent, load history only | in progress (see TRANSFORMER_VALIDATION_REPORT.md) |
| Reanalysis (this revision) | all of the above | unified database, four-arm interaction, heterogeneity, economic metrics, failure diagnosis | complete |
| Sensitivity | London/Ausgrid | persistence vs realised temperature (156 contrasts), block length / two-way bootstrap, feedback lag 2, N-HiTS seeds | complete |
| Development (never reported as evidence) | London w2, w6; Ausgrid w3, w6 | method development | – |

## 3. Stored outputs usable without re-running anything

| Output | Location (IBEX unless stated) | Grain | Content |
|---|---|---|---|
| Per-(test day, unit) compact arrays | `results/fv/<cell>/<bb>_<lev>.npz` (London-200, Ausgrid, SSEN; 2.3 GB) | 28 days × N units; half-hour sums | for every method: misses lo/hi, Winkler, width, pinball lo/hi, decision loss (kWh), shortage count/kWh, surplus kWh; forecast-time strata (disagreement, level, ramp, volatility, slot, weekend, realised) per day × bin |
| Same, full London | `full_london_validation/results/cfgA/fv/` (8.9 GB), `cfgB/fv/` | 28 × ~3,960 | core arms + baselines (no state-ablation arms) |
| Selected hyper-parameters per run | `results/raw/<cell>/<bb>_<lev>.json` | run | W, (τ, λ), η, κ, ESS |
| Stage-1 point-forecast errors | `ibex_run/results/candidates`, `results/candidates_nhits`, `results/external/candidates*`, `results/fm_raw` | (unit, 56×48) | standardised errors of every backbone |
| Aggregated tables | `final_validation/tables/T01–T16`, `full_london_validation/tables/T01–T22` (local, committed) | contrast | ratios, CIs, Holm, decision-rule outcomes |
| Figures | `final_validation/manuscript/overleaf/figures`, `full_london_validation/figures` (Fig. 1–15) | – | with plotted data |

**Not stored:** interval bounds per half-hour. The compact arrays keep daily sums per unit, so prediction-level
bounds and half-hourly decisions cannot be rebuilt without re-running calibration. The unified database is therefore
at the unit × day level. This limits two analyses: price-weighted half-hourly costs, and the ordering check of
quantiles across nominal levels. The exception is the single diagnosed household-window, which is recomputed in full.

## 4. Which arms exist where

| Arm (final name) | London-200 / Ausgrid | SSEN | Full London |
|---|---|---|---|
| Global-CP, + L1, + L2, DLAC | all backbones, 90/80/60 % | all, 90/80 % | 7 primary + secondary, 90/80/60 % |
| Native, Native + L2 | C2N, TFN | C2N, TFN | C2N, TFN |
| Conditional scale + global quantile (± L2) | backbones run with `--abl 1` | `--abl 1` backbones | not run |
| State ablation L-* | `--abl 1` backbones (F03, F07a, AV-P6, C2N, TFN) | same | not run |
| ACI, AgACI, PID, PID-SC, CQR, CC, CC+L2, A1+L2 | all | all | all |
| M14 (historical) | all | all | all |

## 5. Identity issue resolved

F05 is **Local LightGBM**: one LightGBM per household (`pilots/ibex_run/fit_candidates.py`, column `lgbm:Local`;
`hcal/cell.py` `SINGLE['F05'] = 'lgbm:Local'`). The full-London report, its table T03 and T20b call F05 "Ridge
Local". That label is wrong; the computations themselves used `lgbm:Local`. Local Ridge (F02, `lin:Local`) is used
only inside the forecast-combination pools and the disagreement set.

## 6. Incomplete or missing

- Full-London cold start: not completed (serial). The parallel rerun by the full-London session is pending and is
  not used here.
- The interaction contrast of the four-arm ablation has never been computed. It is computed in this revision from
  the stored day-level arrays.
- Kernel localisation after conditional scaling: the matched arms exist (Global-CP → conditional scale + global
  quantile → Global-CP + L1, ± L2) for the `--abl 1` backbones. They are analysed here; no new runs are needed.
- PatchTST: not previously run (`fit_dl.py` supports it, but no outputs exist). It is added in this revision.
- Real electricity prices: not aligned (see ECONOMIC_VALUE_REPORT.md).
