# Code and result data: dual-layer adaptive calibration (DLAC)

Repository for the article "Dual-layer adaptive calibration of day-ahead probabilistic demand forecasts for households
and low-voltage feeders" (Ziling Ma, KAUST).

## Contents

| Path | What it is |
|---|---|
| `protocols/` | The pre-specified confirmatory design, and the SSEN protocol both as first frozen and with Amendment A1; `COMMITS.txt` gives the time-stamped commits |
| `selections/selections_all.csv` | Hyperparameters selected in every run: base runs on the three data sets, PatchTST (`ptst`) and full London (`fullA`, `fullB`) |
| `paper_outputs/` | Every table (`.tex`) and figure (`.pdf`) exactly as used in the article and supplement |
| `smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/` | Main project: calibration engine (`hcal/`), run scripts, analysis scripts and stored results. Called `PILOT` below |
| other folders | Modules the main project imports: forecasting code (`pilots/ibex_run`), earlier calibration and combination code, foundation-model inference |
| `reproduce.sh`, `check_tables.py` | Rebuild the figures and tables from the stored results, then compare every table number with the article |
| `MANIFEST.csv`, `SHA256SUMS` | File list with sizes, and checksums |

Inside `PILOT`:

- `EXPERIMENT_DESIGN.md`, `METHODS.md`, `RUN_STATUS.md` (deviations from the design), `REPORT.md`: confirmatory study.
- `final_validation/`: confirmatory aggregation and the SSEN external validation.
- `full_london_validation/`: all eligible London households.
- `analysis/overload_alert/`: post hoc overload alerts and flexibility case.
- `applied_energy_revision/`: unified analysis, economics, PatchTST. `results/figdata/` holds the unit-level data.
- `final_revision/`: post hoc analyses, simulation, and `scripts/v12_verify_claims.py`,
  `scripts/v13_verify_claims.py` and `scripts/v14_verify_claims.py`, which recompute the main statements of the article.

The reports are working records written during the study. They include negative and inconclusive results. Where a
report and the article differ, the article is the current version.

## Names used in the files

`M00` native interval, `M01` Global-CP, `M02` Individual-CP, `M03` Global-CP + L2, `M04` native + L2, `M05` ACI,
`M06` conformal PID, `M07` CQR, `M09` Global-CP + L1, `M12` DLAC, `M14` partial pooling.
Backbones: `F01` Global Ridge, `F03` Global LightGBM, `F05` Local LightGBM, `F06` N-HiTS, `F09` PatchTST, `F07a`
Chronos-2 (point), `F08` TimesFM-2.5 (point), `C2N` and `TFN` their native quantiles, `AV-P*` forecast combinations.
`w0`, `w1`, ... are the evaluation windows. In the unit-level files, `unit` or `id` is the public identifier of the source data set.

## Reproduce

From the stored results, no cluster needed:

```bash
conda env create -f environment.yml
conda activate dlac-tables
bash reproduce.sh
```

The rebuilt files go to `PILOT/applied_energy_revision/manuscript/overleaf/{tables,figures}`. Captions, labels and
layout of several tables were edited by hand for the article, so the rebuilt `.tex` files need not match
`paper_outputs/` word for word; `check_tables.py` compares the numbers. Three items are not written by a table script and
are checked against stored CSV files instead: the simulation table (`final_revision/results/sim_results.csv`), the bootstrap check
(`final_revision/results/v11_boot_check.csv`) and the seasonal-naive row of the point-accuracy table
(`applied_energy_revision/revision_notes/partC/C2_seasonal_naive.csv`). `check_tables.py` also recomputes two
rows or columns from stored results: TimesFM-2.5 point with Global-CP + L2 in `supp_fr_indep`, and CQR under the cost-sensitive policy in `supp_fr_policy`. The table of
selected hyperparameters (`supp_selected`) is recomputed in full from `selections/selections_all.csv`, because the older table
script also counts one timing test.

Everything before the stored results (forecasts, calibration runs, extraction) needs the raw data, a SLURM cluster and,
for the foundation models, N-HiTS and PatchTST, GPUs. See `PILOT/applied_energy_revision/REPRODUCIBILITY.md` and
`PILOT/full_london_validation/REPRODUCIBILITY.md`. Cluster paths are written as `/ibex/user/USER/...`; replace them with your own.

## Data: not included

No raw meter readings, forecasts or per-run interval arrays are included. The unit-level result files contain derived
statistics only (coverage, interval score, cost, and the mean and standard deviation of load per unit and window).
Obtain the data from the original sources:

- London: UK Power Networks, "SmartMeter Energy Consumption Data in London Households", London Datastore, CC BY 4.0.
- Ausgrid: "Solar home electricity data", CC BY 3.0 AU as listed on data.gov.au.
- SSEN: "Smart Meter LV Feeder Usage", SSEN Distribution Data Portal, CC BY 4.0, read from the Weave GeoParquet mirror
  (`s3://weave.energy/smart-meter/`).

Weather and holiday input files are also third-party and are not included.

## Changes made for this repository

The user name in cluster paths was replaced by `USER`. The file `units_full.csv.gz` (107 MB) is stored in two parts because of the file size limit of GitHub;
`reproduce.sh` joins them and checks the result. Nothing else in the stored files was changed. Manuscript
drafts, raw data, logs and large arrays were left out.

## Licence

Code: MIT (see `LICENSE`). Result tables, figures and derived data: CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). The source data keep the licences of their publishers.
