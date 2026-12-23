#!/bin/bash
#SBATCH --job-name=flv_rpool
#SBATCH --partition=batch
#SBATCH --time=14:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --output=logs/slurm/%x_%A_%a.out
# usage (from full_london_validation/): sbatch --array=0-N slurm/rpool_array.sbatch configs/tasks_rpool_<mode>.txt
set -euo pipefail
source /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/slurm/env.sh
F=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/full_london_validation
CMD=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$F/$1")
echo "host $(hostname) task $SLURM_ARRAY_TASK_ID: $CMD start $(date -Is)"
/usr/bin/time -f "MAXRSS_KB %M ELAPSED %e USER %U SYS %S" bash -c "$CMD"
echo "end $(date -Is)"
