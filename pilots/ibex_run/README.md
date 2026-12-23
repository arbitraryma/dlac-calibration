# ibex_run — full-scale experiment (London LCL 2013 + Ausgrid 2012-13)

Pilot scripts in `..` are untouched; this folder is the config-driven, reproducible version.

| file | role |
|---|---|
| `config.yaml` | datasets, 8 test windows (td = 120, 150, …, 330), V grid, candidate sets, LightGBM settings, paths |
| `prep_london.py` | all Std-tariff LCL households with ≤1 % missing in 2013 (3,976 kept of 4,443) → `data/lcl2013.npz`, temp, holidays |
| `prep_ausgrid.py` | Ausgrid Solar Home 2012-13 (299 homes) + Open-Meteo Sydney temperature → `data/aus2012.npz` |
| `common.py` | features / linear fits / risk helpers copied from `../ra2.py`; exact simplex solvers (enumeration for M ≤ 5, batched Lawson-Hanson for M = 10) |
| `fit_candidates.py` | stage 1: linear + LightGBM × {Global, K2, K4, K8, Local}; saves errors on 28 val + 28 test days |
| `evaluate.py` | stage 2: rolling weights (`run_roll` protocol), new baselines, adaptive V, DM/BH tests; `--summary` builds tables |
| `figures.py` | weight heatmap (slot × month), example weight trajectories, gain vs load level / variability |
| `slurm/` | `stage1.sbatch` (16-task array), `stage2.sbatch` (eval + summary + figures), `submit.sh`, `check_env.sh` |

Local smoke test: `python fit_candidates.py --config config_smoke.yaml --dataset london --window 1 --smoke`,
then `python evaluate.py --config config_smoke.yaml --dataset london --window 1` and `--summary`.

On IBEX (from this folder): `bash slurm/make_env.sh` (venv from the python/3.11.0 module; `environment.yml` is for conda elsewhere), then `bash slurm/submit.sh`.
Outputs: `results/candidates` (large; stays on IBEX), `results/eval`, `results/tables`, `results/figures`, `logs/`.
