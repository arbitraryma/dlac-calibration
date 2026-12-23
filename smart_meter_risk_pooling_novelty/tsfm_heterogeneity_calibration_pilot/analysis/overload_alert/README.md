# analysis/overload_alert: overload-alert evaluation on SSEN LV feeders

**POST-CONFIRMATORY.** Added on 13 Dec 2026, after the frozen SSEN protocol. Nothing outside this folder is
modified. Results and caveats are in `SUMMARY.md`; the data check is in `00_data_check.md`.

## Pipeline (IBEX paths are relative to the pilot root)

1. `scripts/oa_phase1.py`: data check (meter counts, exact total reconstruction) -> `results/phase1_*`.
   Uses env_fm126, for pyarrow.
2. `scripts/oa_bounds.py`: regenerates the test-day upper bounds with the stored selections, in 90 tasks
   (`configs/tasks_bounds.txt`, IBEX array 57793692). Output goes to `work/bounds/` (about 1 GB, not committed).
   Each task checks its compact arrays against the frozen `results/fv`; all 90 match exactly.
3. `scripts/oa_reduce.py`: thresholds, events, alerts and day-level counts -> `work/counts_*.csv.gz` (not committed),
   `results/thresholds.csv`, `results/alignment_check.json`.
4. `scripts/oa_analyze.py`: metrics, bootstrap contrasts, breakdowns, tables and figures. Runs locally in about
   2 minutes.

## Outputs

- **results/**
  - `metrics_pooled.csv`: every (backbone, level, threshold source, q, count rule, method); pooled over windows.
  - `metrics_by_window.csv`, `metrics_median_interfaceI.csv`.
  - `contrasts_bootstrap.csv`: DLAC vs each comparator; cost ratios at 5/10/20:1 and ΔPOD/FAR/CSI/missed/alert rate,
    with basic 95 % CIs.
  - `contrasts_bootstrap_peak.csv`: the same, for evening-peak and other slots.
  - `metrics_by_disagreement_decile.csv`, `metrics_by_peak.csv`, `per_feeder_cost.csv`.
- **tables/**
  - `table_overload_q{95,99}_{80,90}.tex/.csv`: main tables, using pre-test 28-day thresholds and the last-count
    conversion.
  - `*_train84_last`: thresholds from the 84-day training history.
  - `*_pre28_oracle`: oracle meter count.
- **figures/**
  - `figure_overload_pod_far.pdf/.png/.csv`
  - `figure_overload_missed_by_decile.pdf/.png/.csv`

Method codes: M01 Global-CP, M09 Global-CP + L1, M03 Global-CP + L2, M12 DLAC, M00 Native, M04 Native + L2,
M05 ACI, M06 Conformal PID, M07 CQR (see `applied_energy_revision/METHOD_NAMING_MAPPING.csv`).
