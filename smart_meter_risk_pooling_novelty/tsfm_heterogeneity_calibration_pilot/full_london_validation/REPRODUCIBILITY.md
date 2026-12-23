# Reproducibility (full London)

## Code
- Frozen method code (unchanged, checksummed): `hcal/` (calibration engine, Layer A/B, comparators),
  `final_validation/scripts/fv_cell.py`, `fv_aggregate.py`, `fv_inference.py`, `fv_decision*.py`, `fv_cold.py`,
  `fm_infer.py`, `rpool`, N-HiTS scripts.
- Full-London wrappers (`full_london_validation/scripts/`):
  `flv_lib.py` (exact parallel Layer A engine, population, configs), `flv_run.py` (runs a frozen script with
  FLV paths), `flv_prepare.py` (cache alignment), `flv_point.py`, `flv_point_extra.py`, `flv_population.py`,
  `flv_restrict.py`, `flv_extract.py`, `flv_compute.py`, `flv_manifest.py`, `flv_cold.py` and `flv_cold_analysis.py` (path-only copies),
  `make_tasks.py`; reporting: `flv_tables.py`, `flv_figures.py`, `flv_ms_tables.py`, `flv_build_pdf.py`,
  `flv_package.py`.
- SLURM: `full_london_validation/slurm/*.sbatch`; task lists: `configs/tasks_*.txt`.

## Order of execution (IBEX, SLURM only)
1. `flv_manifest.py pre`; equivalence check (`configs/tasks_equiv.txt`).
2. FM inference (`slurm/fm_gpu.sbatch`, `fm_infer.py --hh all`), N-HiTS (`slurm/nhits.sbatch`).
3. `flv_prepare.py` (Config A, B, N-HiTS), `rpool` arrays (`slurm/rpool_array.sbatch`).
4. Calibration arrays: `sbatch slurm/array.sbatch configs/tasks_<X>.txt` for A_main, A_060, A_sec, A_lag,
   A_nested, B_main, B_nhits, dec.
5. `fv_aggregate.py` per results root; `flv_restrict.py` + aggregate (`--strata 0`) for r200;
   `fv_inference.py`; `fv_decision_agg.py`.
6. `flv_point.py`, `flv_point_extra.py` (FLV_MODE=A/B), `flv_population.py`, `flv_extract.py`, `flv_compute.py`.
7. `flv_manifest.py post` and `compare`.
8. Locally: `python3 full_london_validation/scripts/flv_tables.py`, `flv_figures.py`, `flv_ms_tables.py`
   (from `tsfm_heterogeneity_calibration_pilot/`), then `flv_build_pdf.py`, `flv_package.py`.

## Seeds
Bootstrap seeds as in `fv_aggregate.py` (B = 2000, L = 7) and `fv_inference.py` (B = 5000); point and decision
bootstraps seed 20261211; nested subsets and cold-start targets seed 20261210; N-HiTS seed 0.

## Integrity
`results/manifest_pre.csv`, `results/manifest_post.csv` (SHA-256 of every preserved and reused file, relative paths)
and `results/manifest_compare.csv` (all roles unchanged). Each zip carries `SHA256SUMS.txt` for its own contents.

## Environment
IBEX conda environment of the 200-household study, activated by `slurm/env.sh` (unchanged); local reporting: Python 3 with pandas, matplotlib, markdown; headless Chrome for
the report PDF; TinyTeX (pdfLaTeX + BibTeX) for the manuscript.
