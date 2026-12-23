# Experiment completion status

*Final validation, 10 December 2026.*

**Overall status: all planned final-validation experiments completed.** No job is running or pending.

**Where things are.**
- All computation ran on IBEX through SLURM; nothing heavy ran on login nodes.
- Large prediction caches stay on IBEX, under
  `/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/`.
- Committed outputs are the per-run summaries, aggregated CSVs, tables, figures and scripts.
- SLURM logs of every job listed below (1789 files) are in `final_validation/logs/fv_slurm_logs.tgz`.

**What was preserved.**
- The preregistration (commit 2080e93).
- All phase-1 results (commit 3c51dae and before).

## 1. Completed experiments

| Block | Purpose | SLURM jobs | Tasks | Outcome |
|---|---|---|---|---|
| SSEN extraction | Read the Weave mirror; feeder eligibility and sampling (Amendment A1) | 57601958 (fv_arrow), 57606957 (inspection), 57608044 (build) | 3 | done: 300 feeders, 304 days |
| SSEN stage 1 | Ridge / LightGBM candidates and pools, 5 windows | 57608452, 57608862 (rpool_ext) | 10 + 125 | done |
| SSEN FMs | Chronos-2 and TimesFM-2.5 inference, 5 windows | 57608453 | 10 | done |
| SSEN N-HiTS | N-HiTS fit and predict, 5 windows | 57608454 | 5 | done |
| SSEN calibration | All methods, all backbones, 90 / 80 % | 57608863 (rc_ext), 57608864 (fv_ext) | 140 + 140 | done |
| SSEN aggregation | E1–E6, B = 2000 | 57650853; preliminary 57642136 (B = 1000, superseded) | 1 + 1 | done |
| SSEN point accuracy | nMSE / MAE per backbone | 57642162 | 1 | done |
| N-HiTS held-out | Train N-HiTS on the confirmatory cells, 3 seeds | 57602501–57602503 | 36 | done |
| N-HiTS calibration | Pools and calibration | 57608785, 57608786, 57608787 | 120 + 120 + 72 | done |
| N-HiTS aggregation | B = 2000 | 57624418 | 1 | done |
| Confirmatory recalibration | All final-validation methods and baselines on the 12 confirmatory cells | 57608683 + 57609400 (fv_conf), 57608684 + 57609401 (rc06), 57609402 (fv06), 57638565 (2 reruns) | 260 + 84 + 84 + 2 | done |
| Confirmatory aggregation | B = 2000 | 57622630 | 1 | done |
| Inference robustness | L = 3/7/14, two-way, basic vs percentile, B = 5000 | 57622631 | 1 | done |
| Temperature-leakage sensitivity | Persistence temperature, full recompute | 57609781–57609785 | 1 + 12 + 1 + 60 + 60 | done |
| Leak aggregation | B = 2000 | 57622632 | 1 | done |
| Feedback latency | Lag 2, with and without η reselection | 57609799 | 48 | done |
| Cold start (H9) | 3 cold-start problems; C2N and AV-P6 | 57601192 (phase-1 fix rerun), 57604082 | 24 + 24 | done |
| Decision study | Per-cell decision losses | 57610701 (confirmatory), 57610702 (SSEN) | 12 + 5 | done |
| Decision aggregation | Paired block bootstrap, B = 2000 | 57652516 | 1 | done |
| Figure data | Household coverage, trajectories, decision detail | 57652618 | 1 | done |
| Pre-launch runs | Two single-task runs (fv_test) before the arrays | 57602032, 57602033 | 2 | done; not read by any aggregation |
| Preliminary aggregations | Checks during the run | 57610482, 57610996, 57615744 | 3 | superseded |
| Compute measurement | Timing over the final run set (560 runs) | `fv_compute.py` on committed run summaries | – | done |

## 2. Failed jobs, causes and resubmissions

| Job | Failure | Cause | Resolution |
|---|---|---|---|
| 57601874–57601876 (fv_nhits) | All 27 tasks failed within seconds | Wrong relative path to the candidate cache (`../smart_meter_risk_pooling_novelty/results/cache/...`) | Path fixed; resubmitted as 57602501–57602503 (36/36 completed) |
| 57602223 (fv_prep) | Assertion | Ran before the N-HiTS caches existed (no `nhits:*` columns) | Rerun after training: 57608455 |
| 57605194 (fv_build) | IndexError | Non-integer index array in the SSEN build | Fixed; 57608044 completed |
| 57608683 (fv_conf) | 217 of 262 tasks failed | Started before the N-HiTS pool files (`eval_pools/P2/...`) existed | The 217 failed tasks were resubmitted as 57609400 with the correct dependency. The 44 completed tasks were kept. |
| 57608684 (rc06) | 58 of 84 tasks failed | Same missing-pool cause | The 58 failed tasks were resubmitted as 57609401; the 26 completed tasks were kept |
| One task each in 57608683 and 57609400 (london_w1 AV-P0 0.9; ausgrid_w4 F07a ablation) | Cancelled after running for more than 6 h | Very slow nodes | Rerun as 57638565 (16 h limit, slow nodes excluded): completed in 34 min and 2 h 44 min. The downstream aggregation dependencies were rewired. |
| 57601006 (phase-1 cold start) | Ran, but with a bug | Masks accumulated across D | Fixed and rerun (57601192). Buggy outputs in `results/cold_buggy/`, not used. |

No result in the final tables comes from a failed or buggy run.

## 3. Implementation errors found and corrected during final validation

1. **Cold-start masking bug** (phase 1). See §2.
2. **FINAL_METHODS.md stated that M12 had zero crossings.**
   - This was false. Verified over 720 summaries: crossings occurred in 86/720 M12 runs, mean share 1.4·10⁻⁵, maximum
     0.147 %.
   - Corrected in the document.
3. **The leak-vs-main comparison first used an incomplete cell set.**
   - This made "C2N Ausgrid M12 vs M03 no longer met" look like a leakage effect.
   - With full cells, the contrast is not met in either run (IS 0.991 → 0.997). Corrected before any report was
     written.
4. **The T15a note gave the p-value floor as 1/(B+1).** The code uses 1/B. Corrected.

## 4. What is complete, partial or untested

| Item (spec section) | Status |
|---|---|
| M12 vs global / online / advanced baselines (confirmatory) | Complete |
| Layer A, Layer B, disagreement, pooling and shrinkage ablations | Complete |
| N-HiTS held-out | Complete (extension) |
| External validation (SSEN, frozen protocol) | Complete: 5/5 eligible windows. Window 2 excluded by Amendment A1, before any forecast. |
| Cold start: problem 1 (no own feedback yet; D = 0 … 28) | Complete |
| Cold start: problem 2 (unseen households; D = none) | Complete |
| Cold start: problem 3 (limited forecasting context, i.e. short own history for the forecaster) | **Not tested.** Reported as a limitation. It would need new forecasts with truncated contexts. |
| Decision study (τ = 0.8, 0.9, 0.95; point at 0.5) | Complete |
| Forecast-time risk strata | Complete |
| Leakage audit, including the temperature sensitivity | Complete |
| Inference audit (block lengths, two-way, CI types, B = 5000) | Complete. In T15a, the SSEN C2N 0.9 group used 4/5 windows (it ran before window 0 had finished); the main SSEN analysis uses 5/5. |
| Simulation | Reused, unchanged: 10 settings × 100 replications (Table 11) |
| Compute (§18) | Complete for measured calibration and forecasting cost (T16a, T16b). Scaling in N and in history length is given analytically and from the three datasets' measured times. No dedicated scaling experiment was run. |
| TQA-B / SPCI baselines | **Omitted.** Not implemented. Listed as a limitation. |
| Original AgACI grid | Not verified. An own 8-value grid is used (approximation). |
| Cross-domain validation (for an ML venue) | Not done. Minimal plan in PUBLICATION_READINESS.md. |

## 5. Commits

**Final validation (local, not pushed):**
- 8af7279, 4c286c4, c47b0eb — protocol, methods, SSEN pipeline;
- 90ea0ae — main / ext / leak / preliminary results and scripts;
- the commit containing this document — tables, figures, decision study, figure data, documents, logs and
  FINAL_REPORT.
