#!/bin/bash
#SBATCH --job-name=fm_evalfull
#SBATCH --partition=batch
#SBATCH --time=14:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --output=logs/slurm/%x_%A_%a.out
# usage: sbatch --array=0-N slurm/eval_array.sbatch P0 P3 ...   ; task id -> (pool, rpool task 0..19)
set -euo pipefail
source /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/slurm/env.sh      # cd's to novelty dir
POOLS=("$@"); p=${POOLS[$((SLURM_ARRAY_TASK_ID / 10))]}; t=$((SLURM_ARRAY_TASK_ID % 10))
F=foundation_model_adaptive_combination_pilot
echo "host $(hostname) pool $p task $t start $(date -Is)"
cd $F   # configs use paths relative to the pilot dir
/usr/bin/time -f "MAXRSS_KB %M ELAPSED %e" python scripts/fm_run_task.py --config configs/$p.yaml --task $t
echo "end $(date -Is)"
