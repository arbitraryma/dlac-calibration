# Experiment completion status (full London)

*12 December 2026. Source: SLURM accounting (`sacct`), `results/tables/compute_tasks.csv`, run logs in
`logs/slurm/` and `results/*/runlog/` on IBEX. All jobs ran on compute nodes via SLURM; nothing heavy ran on login
nodes. No preserved file changed (post-run manifest comparison, job 57722566: missing 0, changed 0).*

## Run manifest

| Stage | Job (array) | Tasks expected | Completed | Failed | Notes |
|---|---|---|---|---|---|
| Pre-run checksum manifest | 57657934 | 1 | 1 | 0 | |
| Equivalence re-check (parallel engine vs stored 200-hh outputs) | 57657935 | 1 | 1 | 0 | bitwise equal; an earlier attempt failed on a path bug (fixed, documented in IMPLEMENTATION_EQUIVALENCE_AUDIT.md) |
| FM inference (Chronos-2, TimesFM-2.5, `--hh all`) | earlier GPU jobs | 12 | 12 | 0 | ≈ 7 GPU-h |
| Cache preparation and alignment (A, B, N-HiTS) | 57657936, 57657937, 57667151 | 3 | 3 | 0 | alignment asserted for every window |
| AdaptV pools rpool (A: P0/P3/P6; B: + dev; N-HiTS P2/P7) | 57657938, 57657939, 57656988, 57667152 | 60 + 90 + 2 + 60 | all | 0 | |
| N-HiTS G retrain + L-ft (seed 0) | 57667150 | 6 | 6 | 0 | ≈ 5 GPU-h |
| Profiling (dev window w2) | 57658722 | 12 | 12 | 0 | |
| Calibration Config A, main (6 windows × 9 backbones × 2 levels) | 57662251 | 108 | 108 | 0 | |
| Calibration Config A, 60 % level | 57667155 | 42 | 42 | 0 | |
| Calibration Config A, secondary backbones | 57667156 | 24 | 24 | 0 | |
| Config A lag-2 latency | 57667157 | 24 | 24 | 0 | |
| Config A nested N (200/500/1000/2000) | 57665481 | 96 | 96 | 0 | |
| Calibration Config B, main | 57665482 | 108 | 108 | 0 | |
| Config B N-HiTS backbones | 57667153 | 36 | 36 | 0 | |
| Decision study A / B | 57667158, 57718507 | 12 + 6 | all | 0 | first B run predated N-HiTS caches; moved to `fv_dec_preNHiTS` and rerun |
| Restricted re-scoring on original 200 (A, B) | 57718038, 57718514 | 2 | 2 | 0 | |
| Aggregation (cfgA, cfgB, nested, r200) | 57717618–22, 57718039, 57718508, 57718510, 57718515 | 10 | 10 | 0 | |
| Decision aggregation A / B | 57718512, 57718513 | 2 | 2 | 0 | |
| Inference robustness (B = 5000, L3/7/14, two-way) | 57718509, 57718511 | 2 | 2 | 0 | |
| Point accuracy A / B (+ extras) | 57662305, 57662306, 57684735, 57684736, 57722613 | 5 | 5 | 0 | first B run predated N-HiTS pools; moved to `point_preNHiTS` and rerun (57722613) |
| Population descriptors | 57671872 | 1 | 1 | 0 | |
| Extraction (influence, family weights, household coverage) | 57722565 | 1 | 1 | 0 | |
| Compute collection | 57717623, 57722572 | 2 | 2 | 0 | rerun after Config B finished |
| Cold start (C2N, AV-P6, 6 windows, 90 %) | 57722596 → 57765324 | 12 | 12 | 0 | first submission cancelled by mistake after 16 min (squeue MM:SS elapsed time misread as hours); unchanged rerun took 45–87 min per task |
| Cold-start analysis (local) | – | 1 | 1 | 0 | `flv_cold_analysis.py` (path-only copy), B = 2000 |
| Post-run checksum manifest + compare | 57722566 | 1 | 1 | 0 | all preserved roles unchanged |

## Deviations from the protocol
1. Cold start: first submission cancelled by mistake and rerun unchanged (above); no deviation in content.
2. Separation of calibration- and evaluation-population effects used Config A nested runs (protocol: Config B);
   Config B restricted re-scoring agrees.
3. Five additional random 200-household subsets were not calibrated; representativeness (T20c) uses descriptor
   percentiles among 1,000 random subsets instead.
4. Cumulative household RMSCE curves were not recomputed (Fig. 7 shows household coverage distributions only).
5. N-HiTS used seed 0 only (the 200-household study had 3 seeds).
6. CQR uses LightGBM pooled quantiles trained with realised temperature in both configs (oracle base, as before).
7. Restricted re-scoring has no SCE_max (stratum arrays are household-aggregated).
8. Heterogeneity-aware shrinkage variants (M15, EBq) were not rerun (outside the final London scope).

## Completeness
All other planned runs completed with no traceback. Tables T01–T22 (32 files incl. sub-tables T14b/T14c) and Figures 1–15 are built from the final outputs.
