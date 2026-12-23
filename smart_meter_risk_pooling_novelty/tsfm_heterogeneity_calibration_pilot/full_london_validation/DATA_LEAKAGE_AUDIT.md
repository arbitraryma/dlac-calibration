# Data-leakage audit (full London)

*12 December 2026. Extends `final_validation/FINAL_DATA_LEAKAGE_AUDIT.md` (items L1–L12) to the full population.
Only items that change with the population are re-examined; the rest carry over unchanged.*

## Summary

| Item | Status at full scale | Action |
|---|---|---|
| L1 realised temperature in stage 1 | Config A uses persistence temperature (lag 48) for all Ridge/LightGBM candidates, disagreement, AdaptV P0/P6 and states; Config B keeps the oracle | A primary, B labelled; conclusions agree in 95 % of cells (T17) |
| L1b CQR base | LightGBM pooled quantiles use realised temperature in both configs | labelled oracle; favours CQR |
| L1c N-HiTS | stage-1 N-HiTS uses realised temperature; Config B only | labelled |
| L2 chronology | unchanged: tuning days 14–27, test days 28–55; forecasts issued at midnight with data up to the previous day | verified in code (same scripts) |
| L3 rolling-window overlap | unchanged | – |
| L4 disagreement d | SD of the 7 P6 point forecasts made at forecast time, within config | verified (config A d uses persistence-temperature candidates) |
| L5 scale model, normalisation, strata | trailing windows only; strata cut on forecast-time quantities; realised-level strata descriptive only | unchanged |
| L7 Layer B feedback timing | lag 1 (day k feedback for day k+1); lag 2 sensitivity run (T14a) | unchanged |
| L8 hyper-parameter selection | on tuning days only, per backbone-window; no full-London test information used | unchanged; no grid, threshold, feature or method change after results |
| L9 cold-start masking | path-only copy of `fv_cold.py`; same 30 % target draw (seed 20261210) over the full population | T14b, T14c |
| L10 target alignment | asserted in `flv_prepare.py` for every window and config: identical ids and order across stage-1, FM and N-HiTS caches, identical targets across FMs, tvar match ≤ 1.7e-6 relative | `results/tables/alignment_{A,B}.csv` |
| L12 FM pretraining overlap | London smart-meter data are in the pretraining corpora of Chronos-2 and TimesFM-2.5 | stated everywhere; full London cannot test FM generalisation |
| New: eligibility mask | `live_mask` uses per-household SD > 1e-3 in training, validation **and test** periods (inherited) | 11–19 households excluded per window; documented as a future-information eligibility rule |
| New: population-dependent AdaptV | AdaptV shrinkage and normalisation use the cross-section of households available at forecast time (training/validation errors), no test data | rebuilt on the full population; reproduces the FM pilot full-panel pools bitwise |
| New: global-model training population | Ridge/LightGBM Global and K-cluster models and N-HiTS G were trained on all eligible households' **training** periods | no test leakage; the same models served the 200-household study |
| New: random-subset selection | nested subsets fixed before results (seed 20261210, protocol §10) | – |

## Temperature effect (T17, Fig. 14)
- Point accuracy: Config B (oracle) improves conventional candidates slightly (lgbm:Global nMSE 0.888 vs 0.893,
  lin:Global 1.022 vs 1.030, AdaptV(P0) 0.808 vs 0.812; lgbm:Local and lin:Local are *worse* under B, 1.654 / 1.160
  vs 1.452 / 1.124). FM forecasts and AdaptV(P3) are identical (no temperature input).
- Calibration: 120 of 126 backbone × contrast × level cells give the same decision under A and B; the 6 that differ
  are all at 80 % (C2N ×3, F03 ×2, F05 ×1) and involve ratios close to the thresholds.

## Conclusion
No new leakage path was introduced by the scale-up. The inherited oracle elements are labelled (CQR base, N-HiTS,
Config B), and Config A removes the realised-temperature input from every primary backbone.
