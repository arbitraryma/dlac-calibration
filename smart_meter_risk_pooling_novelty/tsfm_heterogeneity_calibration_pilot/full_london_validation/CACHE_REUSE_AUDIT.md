# Cache reuse audit (Stage 0)

*10–11 December 2026. Paths relative to `/ibex/user/USER/ra_ms_sap/` on IBEX (local mirror:
`ra_ms_sap/pilots/ibex_run` = IBEX `ibex_run`). The confirmatory copy `/ibex/user/USER/ra_ms_sap_y2/` was not
touched. Checksums of every reused file: `results/manifest_pre.csv`.*

## Common protocol facts verified in the code
- **Windows:** test day td = 120 + 30k (`ibex_run/config.yaml`: first test day 120, step 30), 84 training,
  28 validation, 28 test days; London calendar start 2013-01-01. Day-ahead at midnight, 48 half-hours.
- **Eligibility:** `common.live_mask` = per-household SD > 10⁻³ kWh in training, validation and test periods.
  This uses test-period data availability (a future-information eligibility rule; kept, documented).
- **Standardisation:** per household, training mean and SD (+10⁻⁶) (`common.standardise`, `fm_infer.window_data`).
- **Global models were fitted on all live households.** `fit_candidates.py` (Ridge/LightGBM Global, K2/K4/K8 from
  the stage-1 clustering, Local) and `fit_nhits.py --stage G` train on every household of the stage-1 file
  (`n_train` = 3,965 in w0). The 200-household study used a subset of these outputs, so expanding the evaluation
  population needs **no refit** of any global or cluster model.
- **Temperature:** stage-1 features use the realised temperature at the target half-hour (oracle). The leakage audit
  refit the same models with persistence temperature (lag 48) on all households.

## Audit table

| Backbone / cache | Window | Eligible households | Cached households | Protocol match | Reusable | Action required |
|---|---|---|---|---|---|---|
| Ridge G/K/L, LightGBM G/K/L, oracle temp (`ibex_run/results/candidates/london_w<k>.npz`) | w0–w7 | 3,965 / 3,963 / 3,962 / 3,959 / 3,957 / 3,963 / 3,963 / 3,961 | all | yes (same file the 200-hh study subset) | yes (config B) | none |
| Same, persistence temp (`tsfm…/results/leak/candidates/london_w<k>.npz`) | w0, w1, w3, w4, w5, w7 | as above | all | yes (only temperature input differs) | yes (config A) | none; dev windows w2/w6 have no config-A cache (not needed) |
| LightGBM pooled quantiles for CQR (`results/moe_followup/cqr/london_w<k>.npz`) | w0–w7 | as above | all | yes; oracle temperature | yes | labelled: config A keeps an oracle CQR base on Track I |
| Chronos-2 / TimesFM-2.5 full panel (`foundation_model…/results/fm_raw/*_london_w{2,6}_all.npz`) | w2, w6 | 3,962 / 3,963 | all | yes (same checkpoints, revision, context, API settings) | yes | none |
| Chronos-2 / TimesFM-2.5, 200-hh (`tsfm…/results/fm_raw/*_pilot.npz`) | w0, w1, w3, w4, w5, w7 | ~3,960 | 200 | yes | for the 200 only | **generated the missing households**: full-panel inference with the unchanged `fm_infer.py --hh all` (12 GPU jobs 57656045–56, all completed; outputs in `full_london_validation/results/fm_raw/`) |
| N-HiTS G and L-ft, seeds 0–2 (`tsfm…/results/candidates_nhits/london_w<k>_s<seed>`) | w0, w1, w3, w4, w5, w7 (+ dev 400-hh caches w2, w6) | ~3,960 | 200 (outputs); G model trained on all 3,965 and saved | yes; oracle temperature | the 200 only; G checkpoints reusable | Stage 4 (config B only): predictions for the other households from the frozen G model; L-ft fine-tuning per extra household (≈2.9 s per household on an A100) |
| AdaptV pools, 200-hh (`tsfm…/results/{cache_pools,eval_pools}/P*`) | all | – | 200 | yes, but the AdaptV shrinkage and normalisation are population-dependent | for the 200-hh comparison only | **rebuilt on the full population**: P0, P6 (A, B), P3 (B; temperature-free, reused by A) with unchanged `rpool` (jobs 57656988, 57657938, 57657939; 150 tasks, all completed) |
| AdaptV full-panel P0/P4/P5/P6 of the FM pilot (`foundation_model…/results/eval_pools_full`) | w2, w6 | 3,962 / 3,963 | all | yes (config B) | used as the reproduction reference | reproduced bitwise (IMPLEMENTATION_EQUIVALENCE_AUDIT.md, Test 2) |
| Original adaptive-pooling AdaptV (`ibex_run/results/eval`) | w0–w7 | as above | all | uses the all-10 / 5-subset candidate set of the earlier project, not the P0 pool membership of this study | no (different pool definition) | not used |
| 200-hh calibration outputs (`tsfm…/results/{raw,fv,fv_lag,leak,…}`) | all | – | 200 | yes | reference only | never written; checksummed |

## Notes
- **Household ids, order and alignment** are asserted in `flv_prepare.py` (FM vs stage-1 ids and order, target
  equality across FMs, test variance vs the stage-1 `tvar`, mean load) for every window and config:
  `results/tables/alignment_{A,B}.csv`. No missing or non-finite value occurs in any candidate.
- **Configurations are not mixed.** Config A singles carry the persistence-temperature Ridge/LightGBM columns and
  the same FM columns; disagreement d, AdaptV P0/P6, scales and states are all computed within the config.
- **Seeds.** FM inference is deterministic up to GPU arithmetic (seed 0 set as in the original). Chronos-2 and
  TimesFM outputs for the 200 households may differ in the last bits from the 200-household caches because GPU
  batch composition differs; this is quantified in T20 rather than assumed away.
