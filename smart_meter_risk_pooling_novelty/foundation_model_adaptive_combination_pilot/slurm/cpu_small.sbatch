#!/bin/bash
#SBATCH --job-name=fm_cpu
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/slurm/%x_%j.out
set -euo pipefail
source /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/slurm/env.sh
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/foundation_model_adaptive_combination_pilot
echo "host $(hostname) start $(date -Is) cmd: $*"
/usr/bin/time -v "$@" 2> >(tee -a logs/slurm/time_${SLURM_JOB_ID}.txt >&2)
echo "end $(date -Is)"
