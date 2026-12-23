#!/bin/bash
#SBATCH --job-name=ae_array
#SBATCH --partition=batch
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/applied_energy_revision/logs/%x_%A_%a.out
# usage: sbatch --array=0-(n-1) ae_array.sbatch <task file, one command per line, run from the pilot directory>
set -euo pipefail
source /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/slurm/env.sh
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONHASHSEED=0
CMD=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
echo "host $(hostname) task $SLURM_ARRAY_TASK_ID: $CMD start $(date -Is)"
/usr/bin/time -f "MAXRSS_KB %M ELAPSED %e" bash -c "$CMD"
echo "end $(date -Is)"
