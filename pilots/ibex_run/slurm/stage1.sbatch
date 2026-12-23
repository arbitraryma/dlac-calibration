#!/bin/bash
#SBATCH --job-name=rasap_fit
#SBATCH --array=0-15
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
# Stage 1: one task per (dataset, window). Tasks 0-7 = london w0-7, 8-15 = ausgrid w0-7.
# Submit from ibex_run/:  sbatch slurm/stage1.sbatch     (resubmit failures: sbatch --array=3,9 slurm/stage1.sbatch)
set -euo pipefail
module load python/3.11.0
unset PYTHONPATH   # the module points PYTHONPATH at its own site-packages, which breaks venvs
source /ibex/user/USER/ra_ms_sap/env/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DATASETS=(london ausgrid)
NW=8
ds=${DATASETS[$((SLURM_ARRAY_TASK_ID / NW))]}
w=$((SLURM_ARRAY_TASK_ID % NW))
echo "host $(hostname) dataset $ds window $w cpus $SLURM_CPUS_PER_TASK"
python fit_candidates.py --dataset "$ds" --window "$w" --n-jobs "$SLURM_CPUS_PER_TASK"
