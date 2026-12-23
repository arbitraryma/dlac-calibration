# Overload-alert analysis: Phase 1 data check

**Status: POST-CONFIRMATORY.** This analysis was added after the frozen SSEN protocol
(`final_validation/EXTERNAL_VALIDATION_PROTOCOL.md` and its Amendment A1). It is not part of the
confirmatory evaluation. No existing result, frozen protocol file or frozen SSEN output is modified.

Script: `scripts/oa_phase1.py`, run on IBEX on 13 Dec 2026. Outputs: `results/phase1_report.json`,
`results/phase1_device_count_by_feeder.csv` and `results/phase1_device_count_windows.csv`.

## Where things are

| Item | Location |
|---|---|
| SSEN loader | `final_validation/scripts/ssen_extract.py` (Weave GeoParquet mirror of SSEN "Smart Meter LV Feeder Usage", CC BY 4.0) |
| SSEN panel (frozen) | IBEX `results/external/ssen_raw/ssen2526.npz` (`Y`, `devices`, `ids`, `t0`, `outage_days`) and the raw `pool_<month>.parquet` files |
| Stored calibrated outputs | IBEX `results/fv/ssen_w{0,1,3,4,5}/<bb>_<lev>.npz`, from `final_validation/scripts/fv_cell.py`. PatchTST (F09) outputs are under `applied_energy_revision/results/hcal/fv/`. |
| Day-block bootstrap | `applied_energy_revision/scripts/ae_analysis.py` (`block_weights`: L = 7, B = 2000, seed 20261213, windows resampled independently, basic 95 % intervals) |
| Method naming | `applied_energy_revision/METHOD_NAMING_MAPPING.csv`: Global-CP = M01, Global-CP + L1 = M09, Global-CP + L2 = M03, DLAC = M12, Native = M00, Native + L2 = M04, ACI = M05, AgACI, Conformal PID = M06, PID-SC, CQR = M07, CC, CC+B |

**Gap found: the stored per-half-hour bounds do not exist.** `fv_cell.py` keeps only per-(test day, feeder) sums
from `fvlib.compact2`: miss counts, Winkler score, width and decision losses. The half-hourly upper bounds an alert
rule needs were never written to disk. Phase 2 therefore re-runs the stored calibration code deterministically for
each SSEN task (`scripts/oa_bounds.py`):

- It uses the hyper-parameters already selected and stored in `results/raw/<cell>/<bb>_<lev>.json`. Nothing is
  retrained and nothing is re-tuned.
- Where `fv_cell.py` itself runs its fixed validation-day selection (PID-SC, CC + L2), the same deterministic rule
  is re-run.
- It writes only the test-day upper bounds, into this folder's IBEX work directory.

Every re-run task is checked against the frozen compact arrays. The Winkler score and the upper/lower miss counts
must agree with the stored `results/fv` arrays, element by element.

## 1. Raw SSEN fields and units

The extraction keeps four columns (`ssen_extract.COLS`):

| Field | Unit / type | Use |
|---|---|---|
| `lv_feeder_unique_id` | string, e.g. `SSEN-000300104003` | feeder key |
| `data_collection_log_timestamp` | UTC, half-hourly | time index |
| `total_consumption_active_import` | Wh per half-hour, summed over the feeder's active smart meters | load |
| `aggregated_device_count_active` | count of active smart meters in the aggregate, **per half-hour** | normaliser |

The frozen panel `ssen2526.npz` stores `Y`, the target in kWh per active meter per half-hour, gap-filled. It also
stores `devices`, the raw active-device count per feeder and half-hour, with NaN where the raw row is missing. It
covers 300 feeders × 14,304 half-hours (298 days from 2025-11-01, UTC).

a. **Active-meter count: yes**, per feeder and per half-hour (`devices`). It matches the raw parquet exactly.

b. **Rating or capacity field: none.** The data set has no transformer or feeder rating in kVA, kW or A. The feeder
   ID embeds the secondary-substation code, so ratings could in principle be linked from SSEN's separate network
   data. That would mean joining an external data set whose fields and vintage we have not audited, so it is not
   attempted here. **All thresholds are proxy thresholds**, based on load percentiles.

c. **How the target is built** (`ssen_extract.build`): `PM = Wh / devices`, then `Y = PM / 1000`, in kWh per active
   meter. The 1.16 % of missing half-hours are then filled with the same half-hour 7 days earlier.
   **Total feeder energy can be reconstructed exactly**: `Wh = Y × 1000 × devices` on every observed half-hour
   (4,241,398 of them, 98.84 %). The maximum relative error against the raw parquet is 6e-8, which is float32
   rounding; the maximum absolute error is 0.004 Wh. On the 49,802 gap-filled half-hours, `devices` is NaN and no
   total exists. **Those half-hours are excluded from the event evaluation** because their outcome is unobserved.

Scale: L = 2 × total kWh per half-hour, in kW. The median feeder mean is 12.0 kW, the median feeder maximum is
42.8 kW, and the overall maximum is 333.5 kW.

**What the total means.** The total is the load of the *active smart meters* on the feeder. It is not the full
feeder or transformer load: customers without smart meters, unmetered supplies and losses are missing. Changes in
the active count change this total even when the physical load does not.

## 2. Active-meter count variability

Over the whole 298-day period, per feeder:

- the minimum count has a median of 19 (range 10–93);
- the median count has a median of 28.5;
- max/min has a median of 1.58 (5–95 %: 1.28–3.50);
- the coefficient of variation has a median of 0.076;
- the count changes a median of 180 times.

The max/min ≤ 1.25 rule in the original protocol was dropped by Amendment A1, because the per-meter target makes it
unnecessary.

Max/min of the count within the windows (median over feeders; p95 in brackets):

| window | test 28 d | pre-test 28 d | 84-d training history |
|---|---|---|---|
| w0 | 1.13 (1.37) | 1.08 (1.27) | 1.18 (1.64) |
| w1 | 1.14 (1.43) | 1.13 (1.41) | 1.21 (1.83) |
| w3 | 1.29 (1.82) | 1.13 (1.36) | 1.19 (1.89) |
| w4 | 1.28 (1.64) | 1.29 (1.83) | 1.20 (1.77) |
| w5 | 1.13 (1.53) | 1.28 (1.64) | 1.32 (2.07) |

**Is day k's count known at forecast time (end of day k−1)? No.** Under the paper's information set, the count is
known up to 23:30 of day k−1, the same lag-1 assumption Layer B uses for outcomes. Day k's count is not known.

The conversion therefore uses two counts:

- **Forecasts** are converted to totals with the **last observed count**, at or before 23:30 UTC of day k−1
  (forward-filled across gaps).
- **Outcomes** use the actual count.

On test half-hours, the actual count equals the forecast-time count 32–54 % of the time, depending on the window.
The mean absolute relative difference is 2.3–6.1 %, the 99th percentile 16–31 %, and the maximum 100–325 %; the
mean signed difference is +0.2 % to +0.4 %. Phase 2 reports a sensitivity run that converts forecasts with the
actual (oracle) count, to show how much this choice matters.

## Decision

A meter count exists and total load can be reconstructed exactly on observed half-hours, so Phase 2 proceeds in
total-kW units. Thresholds are proxies (q95, q99 of pre-test total load), computed two ways:

- (i) over the 28 pre-test days of window w (burn-in + calibration, calendar days td−28..td−1);
- (ii) over the 84-day backbone training history (td−112..td−29).

Both use observed half-hours only. No rating-based threshold is possible.
