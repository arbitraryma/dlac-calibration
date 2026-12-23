#!/bin/bash
#SBATCH --job-name=hc_cpu
#SBATCH --partition=batch
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/slurm/%x_%j.out
# usage: sbatch [--array=...] slurm/cpu.sbatch <command ...>   ($SLURM_ARRAY_TASK_ID available to the command)
set -euo pipefail
source /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/slurm/env.sh
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONHASHSEED=0
echo "host $(hostname) task ${SLURM_ARRAY_TASK_ID:-} start $(date -Is)"
/usr/bin/time -f "MAXRSS_KB %M ELAPSED %e" "$@"
echo "end $(date -Is)"
