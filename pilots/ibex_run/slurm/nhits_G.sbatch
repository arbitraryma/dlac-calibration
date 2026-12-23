#!/bin/bash
#SBATCH --job-name=nhits_G
#SBATCH --array=0-11
#SBATCH --constraint=a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
# N-HiTS pilot phase 1: G for every (dataset, window, seed); task = 6*dataset + 3*window_index + seed.
set -euo pipefail
cd /ibex/user/USER/ra_ms_sap/ibex_run
module load python/3.11.0; unset PYTHONPATH; source ../env_dl/bin/activate
DS=(london ausgrid); declare -A WIN=([london]="2 6" [ausgrid]="3 6")
ds=${DS[$((SLURM_ARRAY_TASK_ID / 6))]}; ws=(${WIN[$ds]})
w=${ws[$(((SLURM_ARRAY_TASK_ID % 6) / 3))]}; s=$((SLURM_ARRAY_TASK_ID % 3))
echo "host $(hostname) $ds w$w seed $s"
python fit_nhits.py --dataset $ds --window $w --seed $s --stage G
