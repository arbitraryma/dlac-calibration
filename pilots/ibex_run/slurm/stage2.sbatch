#!/bin/bash
#SBATCH --job-name=rasap_eval
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Stage 2 + summary + figures in one job: evaluates all (dataset, window) candidate files in parallel.
# Submitted by slurm/submit.sh with --dependency=afterok:<stage1 array id>.
set -euo pipefail
module load python/3.11.0
unset PYTHONPATH   # the module points PYTHONPATH at its own site-packages, which breaks venvs
source /ibex/user/USER/ra_ms_sap/env/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PAR=${PAR:-8}
ls results/candidates/*_w*.npz | sed -E 's#.*/([a-z]+)_w([0-9]+)\.npz#\1 \2#' | \
  xargs -P "$PAR" -L 1 sh -c 'python evaluate.py --dataset "$0" --window "$1" > "logs/eval_$0_w$1.log" 2>&1 && echo "done $0 w$1" || { echo "FAILED $0 w$1"; exit 255; }'
python evaluate.py --summary
python figures.py --V 3 7 14 28
