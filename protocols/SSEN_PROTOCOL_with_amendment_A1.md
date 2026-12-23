# External validation protocol (frozen before any external forecast or calibration result)

*Written and committed on 10 December 2026.*
* **What existed at commit time:**
  - The data extraction job (57601958) was running.
  - No external stage-1, N-HiTS, FM, calibration or evaluation output existed.
* **Inputs used to write this protocol:**
  - The original preregistration (commit 2080e93).
  - The confirmatory results on London and Ausgrid (`REPORT.md`, phase 1).
* **Why external validation is needed.** M12 was chosen as the final candidate *after* seeing the confirmatory
  results. This dataset is therefore the first independent test of the simplified framework.

## 1. Dataset
* **Source.**
  - SSEN Distribution "Smart Meter LV Feeder Usage": half-hourly active import per low-voltage feeder, aggregated
    over at least 5 smart meters. Unit: Wh.
  - The portal's Rights field reads "Creative Commons Attribution 4.0"; its licence badge reads "No License".
  - Data are read from the public GeoParquet mirror of the Weave project (Centre for AI and Climate / CEIMIA):
    `s3://weave.energy/smart-meter/<YYYY-MM>.parquet` (eu-west-2, anonymous read).
  - Only rows with `dno_alias == 'SSEN'` are used, so that the licence applying to the data is the SSEN one.
  - The Weave pipeline code is MIT-licensed. The redistributed data carry no separate licence statement.
* **Access.**
  - The SSEN portal itself requires a login for downloads, and NGED's portal sits behind an automated-bot check.
    Neither was used.
  - The mirror was listed and read without credentials. 32 monthly files exist (2024-01 to 2026-08), about 1 GB each.
* **Observation period.** 2025-11-01 00:00 UTC to 2026-08-31 23:30 UTC: 304 days, UTC days, 48 half-hours per day.
* **Pretraining overlap.** Neither checkpoint can have seen these observations:
  - **Chronos-2** (`amazon/chronos-2`, revision 29ec376): `model.safetensors` (LFS oid ddcda3c7…) is identical to
    the weights commit of 2025-10-30 (95a9710). Later commits change documentation only.
  - **TimesFM-2.5** (`google/timesfm-2.5-200m-pytorch`, revision 1d95242 of 2025-10-02): the weights were last
    refreshed on 2025-10-01.
  - The first observation (2025-11-01) is after both weight publications. Commit dates were read from the
    Hugging Face API on 2026-12-10.
  - This rules out pretraining contamination of the exact checkpoints used. It does not rule out other structural
    similarity, e.g. UK household load shapes seen in Low Carbon London.
* **Feeder selection** (`final_validation/scripts/ssen_extract.py`). It uses data properties only, never forecasts
  or outcomes of the test periods:
  1. **First screen** (November 2025 file): at least 95 % of half-hours present and a median active device count
     ≥ 10. A random pool of 900 feeders is drawn (seed 20261210).
  2. **Eligibility over the full period**, after de-duplication:
     - missing ≤ 0.5 % and no gap longer than 4 half-hours;
     - device count min ≥ 10 and max/min ≤ 1.25;
     - 0 ≤ value < 20,000 Wh (the Weave outlier bound);
     - no run of zeros of 2 days or more.
  3. **Sample:** 300 eligible feeders at random (seed 20261210). If fewer than 300 are eligible, all are used.
  4. **Gap filling:** remaining gaps (≤ 4 half-hours) are filled with the value at the same half-hour 7 days
     earlier. The share filled is reported.
* **Target:** kWh per half-hour (Wh / 1000).
* **Exogenous information:** none. No temperature is used. The temperature features of the stage-1 code are
  constant, so all external backbones use only forecast-time information.

## 2. Protocol (unchanged from the confirmatory study)
* **Windows.** 6 rolling windows. Test start day td = 119 + 30 k (k = 0…5), with days counted from 2025-11-01.
  - Each window has 84 training, 28 validation and 28 test days, with day-ahead forecasts at midnight UTC.
  - td = 119 is the first test day for which the 7-day lag features of the training period exist.
  - The last test day is day 297 (2026-08-24).
* **Standardisation** uses the training-period mean and standard deviation per feeder. A live mask is applied as
  in stage 1.
* **Calibration protocol.** Forecast days 0–55, interval days 8–55, tuning days 14–27, test days 28–55. All
  hyperparameter grids and the selection rule (lowest tuning interval score among options with tuning coverage
  within 1 pp, else closest to nominal) are exactly those of `scripts/run_cell.py`. Nothing is tuned on test days.

## 3. Backbones (frozen subset; all are trained / inferred with the unchanged code of the confirmatory study)
* **Stage 1** (`../../../ibex_run/fit_candidates.py`, config `final_validation/configs/config_ssen.yaml`):
  - Ridge Global / K4 / Local; LightGBM Global / K4 / Local (all 10 stage-1 candidates are produced).
  - Pooled LightGBM quantiles (`ext_quant.py`), used for CQR (M07).
* **N-HiTS Global and L-ft** (`fit_nhits.py`, seed 0, unchanged settings).
* **Chronos-2 and TimesFM-2.5**: zero-shot, context 84 days, the frozen wrappers of `fm_infer.py`.
* **Pools:** AdaptV over P0, P3, P6, P2 and P7 (rpool, unchanged).
* **Disagreement d:** the SD of the 7 P6 point forecasts, the same definition as the confirmatory study.
* **Backbones evaluated:** F01, F03, F05, F06, F07a, F07m, F08, AV-P0, AV-P3, AV-P6, AV-P2 and AV-P7 (Track I), and
  C2N, TFN (Track II).
  - **Primary set for the decision rules:** F01, F03, F05, F06, F07a, F08, AV-P0, AV-P6.
  - **If a backbone fails to train or infer:** it is reported as missing. It is not replaced.

## 4. Methods (code frozen at the commit of this protocol)
* `scripts/run_cell.py --set core` (all original core methods), then `final_validation/scripts/fv_cell.py`.
  - **Primary method:** M12 = M09 + Layer B, with the global (ρ = 1) calibration distribution.
  - **Comparators:**
    - M01, M03, M04 (Track II), M05 (ACI), M06 (Conformal PID, P + I), M07 (CQR) and M14 (original full method);
    - AgACI, PID-SC (approximation), CC and CC+B (linear conditional conformal, approximation), and A1 +B (level-only
      localisation);
    - the state ablation (L-*), which is run for C2N, TFN, F03, F07a and AV-P6.
* **Levels:** 90 % (primary), 80 % (secondary; the native-matched level for TimesFM-2.5).

## 5. Metrics and inference
* **Metrics:**
  - marginal and tail coverage;
  - household (feeder) RMSCE and the share of feeders within ±5 pp;
  - SCE_max over disagreement deciles;
  - interval (Winkler) score, tail pinball losses and mean width;
  - decision loss in kWh.
* **Inference:**
  - Paired moving-block bootstrap over test days: block 7, B = 2,000, day blocks drawn per window and shared by all
    feeders of the window, windows resampled independently and pooled.
  - Basic bootstrap CIs and p-values, as in the confirmatory analysis after its documented deviation, with
    percentile CIs also reported.
  - Holm correction within each backbone across the E1–E2 tests.

## 6. Decision rules (thresholds of the preregistration: RMSCE 0.5 pp, SCE_max 1 pp, IS 1 %)
**Guardrails.** In each comparison, the IS ratio's upper basic bound must be < 1.01, and the coverage of the
proposed arm must be within ±1 pp of nominal.

| ID | Question | Comparison (90 %) | "Met" for a backbone | Classification |
|---|---|---|---|---|
| E1 | Layer A adds value after online correction | M12 vs M03, primary Track I set | SCE_max or IS threshold met with Holm-adjusted CI excluding 0, guardrails hold | supported ≥ 6/8 backbones; partially 1–5 with no significant harm elsewhere; not supported otherwise |
| E2 | The simplified stack improves on pooled conformal | M12 vs M01, primary Track I set | any of RMSCE, SCE_max, IS met, guardrails hold | as E1 |
| E3 | FM native intervals | C2N at 90 % and TFN at 80 %: M12 vs M04 and M12 vs M01 | as E2 | reported per backbone |
| E4 | Advanced baselines | M12 vs M05, AgACI, M06, PID-SC, CC+B (each), all backbones | IS improvement ≥ 1 % with CI excluding 0 and no coverage guardrail failure | "M12 beats baseline X" claimed only where met for ≥ 6/8 primary backbones |
| E5 | Partial pooling | M14 vs M12 | as E2 | pooling is re-admitted only if supported |
| E6 | Disagreement beyond simple states | L-yud+B vs L-yu+B; L-yd+B vs A1+B (ablation backbones) | SCE_max or IS met | reported; no claim of universal usefulness unless met for all ablation backbones |

* **If M12 fails:**
  - The failure is reported and its mechanism investigated. The method is not modified on these data.
  - No other external dataset is substituted for this one.
* **Post-hoc changes:** any post-hoc modification would require a new development protocol and fresh data.

## Amendment A1 (10 December 2026, before any external forecast, using data properties only)
**Why.** The first build found no feeder that met the §1 eligibility rules. Inspecting data properties (no
forecasts) showed four things:
* **Outage days.** Three system-wide outage days with < 10 % of the pool present: 2025-11-21, 2026-01-20 and
  2026-05-19.
* **Month boundaries.** Partial losses of about 6 half-hours on the first day of each month.
* **Unstable meter counts.** Active meter counts drift (last-30 / first-30-day median ratio: 10th percentile 0.63,
  median 0.93, 90th percentile 1.23), so total feeder consumption mixes demand with meter-count changes.
* **Outlier bound too strict.** The 20,000 Wh feeder-level bound rejects large feeders in winter.

**Changes.**
1. **Target:** consumption per active meter, in kWh per meter per half-hour (total Wh / active device count /
   1000). This is the average household demand on the feeder.
2. **Eligibility** is evaluated on days 0–297, excluding the system-wide outage days. A feeder is eligible if:
   - missing ≤ 1 % and no gap longer than 12 half-hours;
   - active device count ≥ 10 throughout;
   - 0 ≤ per-meter value ≤ 10 kWh per half-hour;
   - no run of zeros of 2 days or more.
   The max/min device-ratio rule is dropped: normalising per meter makes it unnecessary.
3. **Filling:** outage days and remaining gaps are filled with the value 7 days earlier.
4. **Windows:** window k = 2 (test days 179–206) is excluded because its test period contains the system-wide
   outage day 2026-05-19. The external evaluation uses windows k ∈ {0, 1, 3, 4, 5}.
   - The filled outage days 2025-11-21 and 2026-01-20 lie in training or validation periods only.
   - The E1/E2 count thresholds are unchanged (they count backbones, not windows).

All other sections are unchanged.
