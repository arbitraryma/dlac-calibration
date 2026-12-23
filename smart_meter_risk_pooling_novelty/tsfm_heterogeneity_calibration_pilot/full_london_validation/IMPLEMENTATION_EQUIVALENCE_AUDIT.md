# Implementation equivalence audit (Stage 1)

*11 December 2026. Completed before any confirmatory full-London calibration task was submitted.*

## What was changed, and what was not
- **Method code is untouched.** `hcal/*.py`, `scripts/run_cell.py`, `final_validation/scripts/fv_cell.py`,
  `final_validation/fvlib.py`, `rpool/*`, `conformal/pointfc.py` and the FM wrappers are the files of commit
  `88795d6`. Their SHA-256 checksums are in `results/manifest_pre.csv` and are re-checked at the end
  (`manifest_post.csv`).
- **New code (`scripts/flv_lib.py`, `scripts/flv_run.py`):**
  1. *Routing.* `hcal.cell.load_cell` is replaced by a copy that reads this study's caches (config A or B, or the
     original 200-household caches in `orig` mode), with an optional fixed household subset (nested N). The data
     computations (layout, disagreement, native quantiles, CQR base, AdaptV residuals) are line-for-line those of
     the original function.
  2. *Parallel engine.* `hcal.engine.Calibrator.quantiles` loops over 48 interval days × 8 slots; each (day, slot)
     unit is independent. The replacement runs the same per-unit code in forked worker processes and writes each
     unit's result into the same arrays. Summation order inside a unit is unchanged; only the order in which units
     finish differs, and units do not interact. Diagnostics (ESS, infinite-quantile counts) are accumulated exactly
     as before.
  3. *Thread setting.* Jobs run with BLAS threads = 1 (the original runs used 4). This affects only BLAS-reduced
     quantities (the OLS scale fit, tuning-score sums): see the last-digit differences below.
- No approximation (ANN, subsampling, altered bandwidths, approximate quantiles) is used anywhere.

## Test 1: original 200-household tasks rerun with the new code
Three tasks with distinct code paths were rerun in `orig` mode (original caches, original 200 households) and
compared with the stored outputs of the final validation: every array key of `results/raw/<cell>/<bb>_<lev>.npz`
(interval-score sums, miss counts, widths, strata, Layer B θ paths, ESS) and of `results/fv/...` (all baselines,
ablations, decision losses), and the selected hyperparameters in the JSON files.

| stage | cell | task | arrays compared | max relative difference | selected W, (τ, λ), η, κ, γ, PID (lr, k), PPval ρ | wall time (new / original, s) |
|---|---|---|---|---|---|---|
| run_cell | london_w0 | F07a 90 % (core) | 384 | **0 (bitwise)** | identical | 204 / 518 |
| run_cell | london_w0 | C2N 80 % (full) | 715 | **0** | identical | 602 / 2,106 |
| run_cell | london_w3 | AV-P6 90 % (full) | 494 | **0** | identical | 295 / 3,201 |
| fv_cell | london_w0 | F07a 90 % (--abl 1) | 2,156 | **0** | identical | 1,468 / 5,276 |
| fv_cell | london_w0 | C2N 80 % | 996 | **0** | identical | 1,064 / 1,520 |
| fv_cell | london_w3 | AV-P6 90 % (--abl 1) | 1,413 | **0** | identical | 1,180 / 6,799 |

- The JSON files differ only in the last one or two digits of two logged quantities of the AV-P6 task: one tuning
  interval score (3.004066399223895**6** vs …**5**) and the OLS scale coefficients (−0.181634263678908**25** vs
  …**11**). These are BLAS-thread rounding effects (threads 1 vs 4). They change no selection and no stored array.
- Endpoints, thresholds, selected hyperparameters, coverage, RMSCE, SCE_max, interval score, width, Layer B updates
  and fallbacks are all derived from these arrays, so they are identical too.
- Table: `results/tables/equivalence.csv` (script `scripts/flv_equiv_check.py`).

## Test 2: AdaptV on the full population
The config-B full-population caches of the development windows (w2, w6) were rebuilt by `flv_prepare.py` and the
P0 and P6 pools re-run with `rpool` (unchanged). All 80 output files (`vfree.npz` and `fam_*.npz` for V ∈ {3, 7, 14,
28}) are **identical** (max absolute difference 0) to the FM pilot's full-panel run (`eval_pools_full/P0FULL`,
`P6FULL`), which used the same inputs. Table: `results/tables/adaptv_full_repro.csv`.

## Test 3: cache alignment (every full-population window, both configs)
`flv_prepare.py` asserts, per window: FM household ids equal to the stage-1 ids and order; FM realised target equal
across Chronos-2 and TimesFM (max |Δ| = 0); test-period variance of the FM target vs the stage-1 `tvar` (max relative
difference ≤ 1.7·10⁻⁶); training mean load equal (rtol 10⁻⁵); no non-finite value in any candidate. All passed
(`results/tables/alignment_A.csv`, `alignment_B.csv`). Chronos-2 native quantile crossing share 0.13–0.23 %
(TimesFM 0, by construction of its API setting).

## Tolerances used for the full-London runs
No tolerance was needed: the reproduction is bitwise. Any future difference beyond 10⁻⁹ relative in an array, or any
change of a selected hyperparameter, would invalidate the optimised code.
