# Transformer validation report: PatchTST (post-confirmatory backbone)

**Status: complete.** All 17 cells were trained, calibrated and analysed:

- London-200: windows 0, 1, 3, 4, 5, 7.
- Ausgrid: windows 0, 1, 2, 4, 5, 7.
- SSEN: windows 0, 1, 3, 4, 5.

Calibration covers the 90 % and 80 % levels. No cell failed or was dropped.

**Evidence tier.** *Post-confirmatory added backbone.* PatchTST was not part of the preregistration or of the frozen
SSEN protocol. It was added in this revision to cover the supervised-Transformer family. DLAC and its tuning rule
were **not** changed for it.

## Protocol

| Item | Setting |
|---|---|
| Model | neuralforecast `PatchTST`, library-default architecture (patching, channel independence) |
| Inputs | load history only (no temperature or calendar); input 336 half-hours (7 days), horizon 48 |
| Scaling | training-period mean/SD per unit (identity scaler inside the model), as for N-HiTS |
| Training | one global model per data set × window on all units; ≤ 3,000 steps, lr 1e-3, batch 256 series / 1,024 windows, early stopping (patience 5 checks of 100 steps) on the last 7 training days; seed 0 |
| Forecasting | 56 midnight day-ahead forecasts, no refitting |
| Pipeline | unchanged N-HiTS global pipeline (`ibex_run/fit_nhits.py`, evaluation-household adaptation of `final_validation/scripts/fit_nhits_fv.py`); only the model is swapped (`scripts/fit_patchtst_ae.py`) |
| Calibration | unchanged `run_cell` / `fv_cell` engine via `scripts/ae_ptst_cell.py`; the stored outputs reproduce the engine's reference scores exactly (max abs. difference 0.0) |
| Disagreement set | unchanged; PatchTST does not enter the state |
| Hardware | RTX 2080 Ti (P6000 and V100 are not supported by the torch 2.11 / cu128 build) |

**Smoke test** (job 57767249; A100; London w0; 200 steps; 50 evaluation households): 40 s, no NaN columns.

**Full run** (job array 57767250):

- 17 / 17 completed; 80–298 s per cell (median 229 s).
- Training units: 3,957–3,965 (London), 298–299 (Ausgrid), 300 (SSEN).
- Steps until early stopping: 900–3,000.

Validation MSE (standardised), as a sanity check:

| Data | Validation MSE |
|---|---|
| London | 0.67–1.36 |
| Ausgrid | 0.56–1.37 |
| SSEN | 0.37–0.44 |

The calibration chain is jobs 57767712–57767716.

## Point accuracy (normalised MSE, test days)

| Data | PatchTST | N-HiTS | Global LightGBM | Chronos-2 |
|---|---|---|---|---|
| London | 0.990 | 0.963 | 0.908 | 0.802 |
| Ausgrid | 1.238 | 1.252 | 1.141 | 1.020 |
| SSEN | 0.369 | 0.366 | 0.400 | 0.334 |

PatchTST is about as accurate as N-HiTS. On the household data it is less accurate than the tree models.

## Calibration results (90 %; pooled over windows)

| Data | Arm | Coverage | RMSCE | SCE_max | IS |
|---|---|---|---|---|---|
| London | Global-CP | 90.14 | 3.33 | 4.29 | 3.680 |
| | Global-CP + L1 | 90.43 | 3.42 | 1.73 | 3.531 |
| | Global-CP + L2 | 89.81 | 2.08 | 4.03 | 3.650 |
| | DLAC | 89.97 | 1.74 | 1.19 | 3.496 |
| Ausgrid | Global-CP | 89.88 | 2.60 | 6.87 | 3.957 |
| | Global-CP + L1 | 90.53 | 3.04 | 2.24 | 3.689 |
| | Global-CP + L2 | 89.81 | 1.69 | 6.59 | 3.940 |
| | DLAC | 90.00 | 1.52 | 1.02 | 3.656 |
| SSEN | Global-CP | 90.20 | 1.84 | 1.44 | 2.435 |
| | Global-CP + L1 | 90.27 | 1.99 | 1.11 | 2.388 |
| | Global-CP + L2 | 89.91 | 1.50 | 1.52 | 2.433 |
| | DLAC | 89.96 | 1.34 | 0.83 | 2.385 |

DLAC IS ratios with paired 95 % CIs at 90 % (80 % in brackets):

| Reference | London | Ausgrid | SSEN |
|---|---|---|---|
| Global-CP | 0.950 (0.967) | 0.924 (0.951) | 0.979 (0.987) |
| Global-CP + L2 | 0.958 [0.956, 0.960] (0.969) | 0.928 [0.918, 0.938] (0.950) | 0.980 [0.979, 0.980] (0.987) |
| Global-CP + L1 | 0.990 | 0.991 | 0.999 |
| CQR | 0.991 [0.981, 1.000] (0.999) | 0.998 [0.983, 1.009] (**1.019**, CQR better) | 0.917 (0.934) |
| Conditional Conformal | 0.961 | 0.942 | 0.988 |
| ACI / AgACI / PID | 0.945–0.954 | 0.906–0.921 | 0.977–0.980 |

**Interaction** (IS, % of Global-CP):

| Data | 90 % | 80 % |
|---|---|---|
| London | −0.13 [−0.39, −0.00] | −0.29 |
| Ausgrid | −0.40 [−0.45, −0.19] | −0.70 |
| SSEN | −0.09 [−0.15, −0.03] | −0.06 |

The RMSCE interaction is −0.32 to −1.41 pp.

**Unit level** (90 %, vs Global-CP + L2):

| Data | Median unit-window change | Win rate | Share > 5 % worse | Cost win rate (19:1) |
|---|---|---|---|---|
| London | −3.3 % | 89 % | 1.8 % | 74 % |
| Ausgrid | −6.0 % | 93 % | 1.8 % | 81 % |
| SSEN | −1.9 % | 95 % | 0.1 % | 68 % |

**Decision costs** (DLAC / Global-CP + L2):

| Data | 9:1 | 19:1 | 1:19 |
|---|---|---|---|
| London | 0.977 | 0.972 | 0.920 |
| Ausgrid | 0.952 | 0.939 | 0.889 |
| SSEN | 0.995 | 0.994 | 0.959 |

All cost CIs lie below 1. Shortage frequency changes by at most 0.13 pp.

## Conclusion

PatchTST reproduces the pattern of the other backbones on all three data sets:

- Layer 1 brings efficiency and state calibration but raises RMSCE.
- Layer 2 repairs RMSCE.
- DLAC is best on all three calibration metrics, and the interaction is small and favourable.

As with the other models, CQR is competitive in London and Ausgrid and clearly worse on SSEN. The result is
reported as post-confirmatory support, not as confirmatory evidence.

## Effect on the manuscript

PatchTST is included in:

- main Tables 3–7 and Figures 3, 5, 7 and 8 (medians over seven Interface-I backbones);
- Supplementary Tables S3, S4, S6 and S7;
- Supplementary Section S6 (protocol).

All medians in the text were recomputed with PatchTST included. Examples:

| Quantity | Before | After |
|---|---|---|
| DLAC vs Global-CP, IS, medians (London / Ausgrid / SSEN) | 6.0 / 8.3 / 4.0 % | 5.8 / 7.7 / 4.0 % |
| Interaction CIs below zero | 17 / 18 | 20 / 21 |
| DLAC vs CQR at 90 %, London / Ausgrid | 1.7 / 2.3 % | 0.9 / 2.2 % |
