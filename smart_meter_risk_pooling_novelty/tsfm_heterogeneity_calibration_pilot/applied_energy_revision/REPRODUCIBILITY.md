# Reproducibility instructions (Applied Energy revision)

## Environment

- **Paths.** All commands run from the pilot directory `tsfm_heterogeneity_calibration_pilot/`; on IBEX that is
  `/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot`.
- **Calibration engine.** `hcal/`, `scripts/run_cell.py` and `final_validation/scripts/fv_cell.py`, all unchanged
  since final validation. The environment is `smart_meter_risk_pooling_novelty/slurm/env.sh` (numpy, scipy,
  scikit-learn).
- **Extraction (pyarrow).** `/ibex/user/USER/ra_ms_sap/env_fm126` (`slurm/ae_cpu.sbatch`).
- **Deep learning (PatchTST).** `ibex_run/../env_dl`, which has torch 2.11 + cu128 and neuralforecast. It needs GPUs
  with compute capability ≥ 7.5 (A100, RTX 2080 Ti); P6000 and V100 are not supported by this torch build.
- **Local figures and tables.** Python 3.11 with pandas, numpy and matplotlib.
- **LaTeX.** TinyTeX / TeX Live 2025 with `latexmk -pdf`.
- **Random seeds.** Bootstrap seed 20261213; PatchTST seed 0; the calibration engine is deterministic given its
  inputs.

## Pipeline (all steps after the stored stage-1 and calibration outputs)

| Step | Command (IBEX: wrap with `sbatch applied_energy_revision/slurm/ae_cpu.sbatch` or `ae_cal.sbatch`) | Output |
|---|---|---|
| 1. Unified database | `python applied_energy_revision/scripts/ae_extract.py {base,full,ptst}` | `results/extract/*_<root>.parquet` |
| 2. Paired bootstrap, interaction, decomposition | `python applied_energy_revision/scripts/ae_analysis.py main base full ptst` | `results/analysis/{arms,contrasts,interaction,decomp}_<root>.csv` |
| 3. Heterogeneity | `python applied_energy_revision/scripts/ae_analysis.py hetero base full ptst` | `results/analysis/hetero*_<root>.csv` |
| 4. Figure data (strata, units) | `python applied_energy_revision/scripts/ae_figdata.py base ptst` | `results/figdata/` |
| 5. Point accuracy | `ae_cal.sbatch applied_energy_revision/scripts/ae_point.py` | `results/point/` |
| 6. Failure diagnosis | `ae_cal.sbatch applied_energy_revision/scripts/ae_failure_diag.py` | `results/failure/london_w0_F05_0.9_MAC002612.*` |
| 7. Exclusion sensitivity | `python applied_energy_revision/scripts/ae_failure_sens.py` | `results/failure/full_london_exclusion_sensitivity.csv` |
| 8. Economics (local) | `python scripts/ae_economics.py` | `results/economics/` |
| 9. Figures (local) | `python scripts/ae_figures.py` | `manuscript/overleaf/figures/*.pdf`, `manuscript/figure_data/*.csv` |
| 10. Tables (local) | `python scripts/ae_tables.py && python scripts/ae_supp_tables.py` | `manuscript/overleaf/tables/*.tex`, `manuscript/table_data/*.csv` |
| 11. Compile | `cd manuscript/overleaf && latexmk -pdf main.tex supplement.tex` | `main.pdf`, `supplement.pdf` |

Steps 8–11 need only the CSVs under `results/{analysis,economics,figdata,point,failure}`. These are small; copy
them from IBEX with rsync.

## PatchTST (added backbone)

1. Smoke test: `sbatch applied_energy_revision/slurm/patchtst_smoke_debug.sbatch` (London w0, 200 steps).
2. Training: `sbatch applied_energy_revision/slurm/patchtst_full.sbatch` (array 0–16 over the 17 confirmatory and
   external cells). It writes `results/candidates_patchtst/<cell>_s0.npz`; SSEN writes to
   `results/external/candidates_patchtst/`.
3. Calibration and analysis chain: `bash applied_energy_revision/slurm/ptst_chain.sh <training job id>`. This runs
   `run_cell` (selection), `fv_cell` (evaluation), extraction, analysis, figure data and point accuracy.
   - Calibration writes into `applied_energy_revision/results/hcal/` through `HCAL_RESULTS`. Final-validation
     results are never overwritten.
   - The wrapper `scripts/ae_ptst_cell.py` adds the PatchTST errors as backbone F09 to the unchanged cell loader.

## Data

The data are not redistributed; download them from their original sources.

- **London.** UK Power Networks Low Carbon London, London Datastore.
- **Ausgrid.** Solar Home electricity data.
- **SSEN.** "Smart Meter LV Feeder Usage" (public mirror; protocol amendment A1).

Preprocessing and sampling are documented in `final_validation/EXTERNAL_VALIDATION_PROTOCOL.md`; window definitions
are in the configs under `configs/` and `final_validation/configs/`.

## Overleaf

Upload `APPLIED_ENERGY_REVISION_OVERLEAF.zip`, set the compiler to pdfLaTeX, and compile `main.tex` and
`supplement.tex`. The ZIP was tested by unzipping into an empty folder and compiling both documents.
