# Stage 0 audit (9 December 2026)

## Repository
* Git root: `ra_ms_sap/`. The top commits are a762ffc (FM pilot results) and 1a3589d (FM pilot design).
* There are unrelated uncommitted changes elsewhere (`pilots/`, `scripts/`). They are left untouched, and only files
  under `tsfm_heterogeneity_calibration_pilot/` are committed by this project.
* Full-panel FM jobs 57565721 and 57566712 have state COMPLETED.
  - Their outputs are in `foundation_model_adaptive_combination_pilot/results/tables_full/`. They are not yet folded
    into that pilot's report.
  - The rebuild check (cache-based vs recomputed AdaptV) has a maximum difference of 3e-4.

## Prediction caches (IBEX; checked from npz headers, no array loaded)
| Cache | Cells | Shape / content | Usable for |
|---|---|---|---|
| `ibex_run/results/candidates/{ds}_w{0..7}.npz` | 16 | E (N, 2688 = 56 d × 48, 10). London N 3957–3965; Ausgrid N 298–299. Columns lin/lgbm × {Global, K2, K4, K8, Local} | F01–F05, P0, P1 |
| `results/moe_followup/cqr/{ds}_w{0..7}.npz` | 16 | Q (N, 56, 48, 6): pooled LightGBM quantiles 0.025 … 0.975 | M07 for point backbones |
| `results/conformal2/states/{ds}_w{0..7}.npz` | 16 | off / day-type states | slot / day-type axes |
| `ibex_run/results/candidates_nhits/{ds}_w{2,6 / 3,6}_s{0,1,2}` | 4 (dev only) | N-HiTS seeds 0–2 | F06, P2, P7 (dev only) |
| FM pilot `results/fm_raw/*_pilot.npz` | 4 (dev) | E, E_alt, Zq (N, 56, 48, Q), Z; levels as native | F07, F08, Track II |
| This project's `results/fm_raw/*_pilot.npz` | 12 (confirmatory) | Same format; inference jobs 57585822 / 57585824 | F07, F08 on C cells |

* **Quantile levels:**
  - Chronos-2 has 21 native levels (0.01, 0.05 … 0.95, 0.99). The pipeline asserts these at load time.
  - TimesFM-2.5 has deciles 0.1 … 0.9, with channel 0 being the mean head.
* **Metadata:** each `fm_raw` file stores ids, mean_load / sd_load (equal to the candidates' standardisation), the
  origins, the window and the context.
  - The FM pilot asserted id and scale equality with the candidate caches on the dev cells.
  - The same assertions run in this project's loader for every cell.
* **Out-of-sample:** each FM forecast for day j uses context strictly before midnight of day j (asserted in
  `fm_infer.py`). The candidates are fitted on the 84 training days, with validation and test days after them.
* **Oracle temperature:** the London Ridge / LightGBM candidates use realised temperature. This is inherited and
  disclosed. The FMs use load only.

## Reuse vs new inference
* **Existing predictions:**
  - Every Ridge / LightGBM backbone and pool P0 / P1 in all 16 cells.
  - FM, P3–P6 and N-HiTS pools in the 4 dev cells.
* **New inference:** Chronos-2 and TimesFM-2.5 in the 12 confirmatory cells (two jobs submitted, about 1 V100-hour).
  The household lists are the London pilot ids that are live in the window, and all live Ausgrid ids.
* **Not possible without new training:** N-HiTS on the confirmatory cells. P2 / P7 stay on the dev cells only.
