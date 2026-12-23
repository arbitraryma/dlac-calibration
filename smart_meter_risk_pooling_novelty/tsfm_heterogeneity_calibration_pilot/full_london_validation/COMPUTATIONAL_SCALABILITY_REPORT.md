# Computational scalability report (full London)

*12 December 2026. Data: `results/tables/compute_tasks.csv` (one row per SLURM task: wall, CPU of parent + forked
workers, peak RSS, workers, host, job), `compute_components.csv` (per-method timers written by `fv_cell.py`, ESS and
fallback shares); tables T18a/b, T19; Fig. 12.*

## 1. Environment
- IBEX CPU nodes (AMD EPYC 9655 / Intel nodes; 16–24 workers per task, BLAS threads = 1); GPU: A100 / V100.
- Exact parallel engine: the per-(day, slot) Layer A body of `hcal.engine.Calibrator.quantiles` runs unchanged in
  forked workers (`flv_lib.par_quantiles`). Reproduces stored 200-household outputs bitwise
  (IMPLEMENTATION_EQUIVALENCE_AUDIT.md). No approximation (no subsampling, ANN or bandwidth change).
- Profiling (dev window w2, Config B, N = 200/500/1000/all) preceded the full run; the dominant timers were the Layer A
  kernel-weighted quantiles (tuning grids and fixed-parameter runs), the A1 level-only grid and the
  conditional-conformal fit (T18b).

## 2. Calibration scaling (forecasts fixed; nested N, Config A, 90 %, C2N/F03/F07a/AV-P6; T18b, Fig. 12)

| N | Layer A at fixed (τ, λ) [s wall] | Layer B [s] | M01 [s] | A1 grid [s] | fv_cell total [s] | run_cell [s] | worker RSS [GB] |
|---|---|---|---|---|---|---|---|
| 200 | 13 | 0.004 | 2.4 | 91 | 1,239 | 465 | 1.4 |
| 500 | 28 | 0.008 | 5.0 | 173 | 1,321 | 644 | 3.3 |
| 1000 | 57 | 0.014 | 9.6 | 333 | 1,589 | 1,066 | 6.4 |
| 2000 | 127 | 0.031 | 20.3 | 786 | 2,370 | 2,352 | 12.2 |
| all (≈ 3,960) | 198–229 | 0.16 | 40 | 1,186–1,427 | 4,407 (core) | 7,159 | 24 |

(medians over tasks; the "all" fv_cell value is the Config A median over all backbones; the original-scope runs with
every ablation take up to 13 h.)

- Layer A cost is **linear in N** (≈ 1.0–1.4 ms wall per household-day with 16–24 workers; ≈ 20–30 ms CPU).
  The 200-household study's serial Layer A took 8.6 ms per household-day on one core.
- Layer B is negligible at every N (< 0.2 s per window, < 0.1 % of M12 time).
- Tuning (the (τ, λ) grid, η and W grids, M10/M11 κ grids) dominates research cost, not deployment.
- Memory grows linearly (state arrays (56 days × N × 8 slots × 6 half-hours) per backbone); 24 GB per worker at
  full N. The parent process loads the full population before subsetting, so its RSS is ≈ 5 GB even at N = 200.
- ESS and fallbacks (Configs A + B, full N): within-household ESS median 38 (task range 19–155), global ESS median
  ≈ 88,000; Layer A fallback to the global quantile in 0.008 % of units (median; max 0.11 %); infinite Layer A
  endpoints in ≤ 0.05 % of units, capped exactly as in the original code (`metrics.cap_infinite`).

## 3. End-to-end scaling
| Stage | Full London cost | Notes |
|---|---|---|
| Stage-1 Ridge/LightGBM G/K/L | reused (already fitted on all households) | original logs |
| Chronos-2 / TimesFM-2.5 inference | 12 GPU jobs, ≈ 7 GPU-h total (A100/V100), 0.2–1.0 h each | unchanged `fm_infer.py --hh all` |
| N-HiTS G retrain + L-ft per household | ≈ 5 GPU-h (A100), 6 windows | seed 0 |
| AdaptV (rpool) P0/P3/P6 (+ P2/P7 for N-HiTS) | 150 CPU tasks (+ the N-HiTS pool tasks) | unchanged `rpool` |
| Calibration (Configs A + B, all methods, all backbones) | ≈ 27,200 CPU-h; 321 run_cell + 345 fv_cell tasks | 616 + 608 wall-hours summed over tasks |
| Nested N study | ≈ 880 CPU-h (A) | 96 tasks |
| Cold start (C2N, AV-P6) | 12 tasks, 45–87 min wall each (16 workers), ≤ 12.6 GB per worker | 7 history lengths per task |
| Aggregation, inference (B = 5000, two-way) | < 3 h on 4 cores per config | |

## 4. Deployment estimate
For one backbone and 4,000 households with fixed hyper-parameters, a daily M12 update (global conformal + Layer A
+ Layer B for one day) needs ≈ 4 s wall on 16–24 cores (≈ 200 s per 48-day window), i.e. well under one CPU-hour per
year of daily operation. Re-tuning (τ, λ, η, W) once per window is the expensive step (≈ 1–2 h wall).

## 5. Answer to RQ6
Runtime and memory grow linearly with N; calibration quality does not change with the number of calibration
households (T19); about 4,000 households is computationally manageable on standard CPU nodes without
approximations.
