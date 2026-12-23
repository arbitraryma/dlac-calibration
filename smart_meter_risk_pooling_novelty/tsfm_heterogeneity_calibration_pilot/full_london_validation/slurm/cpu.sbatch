#!/bin/bash
#SBATCH --job-name=flv_cpu
#SBATCH --partition=batch
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --output=logs/slurm/%x_%j.out
# usage (from full_london_validation/): sbatch slurm/cpu.sbatch <command...>   (run from tsfm_heterogeneity_calibration_pilot/)
set -euo pipefail
source /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/slurm/env.sh
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
export PYTHONHASHSEED=0
echo "host $(hostname) start $(date -Is) cmd: $*"
/usr/bin/time -f "MAXRSS_KB %M ELAPSED %e USER %U SYS %S" "$@"
echo "end $(date -Is)"
