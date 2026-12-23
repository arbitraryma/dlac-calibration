#!/bin/bash
#SBATCH --job-name=fr_arr
#SBATCH --partition=batch
#SBATCH --time=24:00:00
#SBATCH --output=final_revision/logs/%x_%A_%a.out
# usage (from the pilot dir): sbatch --array=0-N%M --cpus-per-task=C --mem=M final_revision/slurm/fr_array.sbatch <taskfile>
set -euo pipefail
source /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/slurm/env.sh
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export FLV_WORKERS=${FLV_WORKERS:-${SLURM_CPUS_PER_TASK:-1}}
CMD=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
echo "host $(hostname) task $SLURM_ARRAY_TASK_ID: $CMD start $(date -Is)"
/usr/bin/time -f "MAXRSS_KB %M ELAPSED %e USER %U SYS %S" bash -c "$CMD"
echo "end $(date -Is)"
