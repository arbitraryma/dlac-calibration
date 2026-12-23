# Run status

| Date | Stage | SLURM | What | State |
|---|---|---|---|---|
| 2026-12-09 | 0 | – | Audit; design committed (2080e93) before any calibration result | done |
| 2026-12-09 | 0 | 57585822, 57585824 | Chronos-2 / TimesFM-2.5 zero-shot inference, 12 confirmatory cells (V100) | running |
| 2026-12-09 | 0 | 57586572 → 57587195 | Cache preparation, dev cells (first attempt failed: household order of FM-pilot caches; fixed by using the FM cache order) | done |
| 2026-12-09 | 0 | 57586573 → 57587196 | Smoke test: ausgrid_w3, C2N, 90 %, 20 households, K = 32 | done (64 method variants, identity error ≤ 4e-17) |
| 2026-12-09 | 1 | 57587443 | Stage 1: dev cells × {C2N, TFN} × {90, 80 %}, full method set | submitted |
| 2026-12-09 | 2 | 57587975 | rpool AdaptV / combination evaluation, 9 pools, 600 tasks | done |
| 2026-12-09 | 2 | 57588022 → 57591465 | Stage 2: 360 cell × backbone × level tasks (first attempt: all failed at load, exact simplex supports for M > 6 not registered in the AdaptV rebuild; fixed) | running |
| 2026-12-09 | 2 | – | AdaptV rebuild check (all pools, cells, V): two-way global per-day SSE vs rpool stored, max relative difference per household-day ≤ 3.1e-7 | done |
| 2026-12-09 | 4 | 57587444 | Simulation: 10 settings × N ∈ {50, 200} × 100 replications × {90, 80 %} | submitted |

## Implementation notes and deviations
* **Infinite quantiles.** The fallback was not wired into the smoke-test version. Under HA ρ, a localised individual
  CDF with small total kernel weight can never reach p, which left 0.6 % infinite bounds. The preregistered rule
  (§5) is now implemented and applies to every method: +∞ is replaced by the unlocalised global quantile.
* **TQA-E.** Lin et al. (2022), eq. 9, coincides with ACI whenever δ ≥ α − 1, so it reproduces ACI exactly at the
  chosen γ unless that branch is hit. It is kept as specified.
* **PP-fix.** ρ ∈ {0.25, 0.5, 0.75}, as designed. The PP-val grid {0, 0.1, …, 1} is reported separately.
* **Bootstrap CI type (deviation, found after the first confirmatory aggregation).** §9 fixed the paired
  moving-block bootstrap but not the CI type. The first run (57601007) used percentile intervals and percentile
  p-values.
  - For RMSCE and SCE_max the point estimate often fell outside its own percentile CI, e.g. H1 London Chronos-2:
    −3.59 pp, CI [−3.43, −3.14].
  - The reason: day-block resampling duplicates days, which adds noise to each household's coverage. That inflates
    every resampled RMSCE (a non-linear statistic), so the bootstrap distribution is shifted.
  - The basic (reflected) bootstrap CI [2θ̂ − q97.5, 2θ̂ − q2.5] and its p-value correct this shift to first order
    and are used for the decisions. The percentile decisions are reported alongside (`*_pct` tables), and block
    lengths 3 and 14 are run as sensitivity analyses.
* **H1 scope fix.** The first aggregation also tested H1 for TimesFM at 90 %. The design (§3, §10) restricts
  TimesFM's H1 to 80 % because its 90 % base is not native, so it is now excluded at 90 %.
| 2026-12-09 | 2 | 57601006 | Cold start: 12 confirmatory cells × {C2N, AV-P6}, 90 % | running |
| 2026-12-09 | 2 | 57601007, 57601062–66 | Aggregation (confirmatory: basic CI, percentile, block 3 / 14; dev) | done / running |
| 2026-12-10 | 4 | 57601006 → 57601192 | Cold start rerun. The first run had a bug: masked target errors were written back to the task object, so the masks accumulated across D. With NaN target scales Layer B saw no misses and θ drifted, giving RMSCE that grew with D. The 14 completed outputs are kept in results/cold_buggy/ (not used). Fixed: unmasked errors are kept separately, and NaN target scales fall back to the donor median. | running |
| 2026-12-10 | FV | 57601958 … 57652618 | Final validation complete: confirmatory recalibration, N-HiTS held-out, SSEN external validation (E1–E6), cold start, temperature leakage, latency, decision study, inference robustness, compute. Job inventory, failures and resubmissions: `final_validation/EXPERIMENT_COMPLETION_STATUS.md`; report: `final_validation/FINAL_REPORT.md/.pdf`. | done |
