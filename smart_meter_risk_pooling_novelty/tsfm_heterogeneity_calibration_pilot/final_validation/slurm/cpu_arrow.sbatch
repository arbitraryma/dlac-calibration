#!/bin/bash
#SBATCH --job-name=fv_arrow
#SBATCH --partition=batch
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --output=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/logs/slurm/%x_%j.out
# usage: sbatch final_validation/slurm/cpu_arrow.sbatch <command ...>   (env_fm126: pyarrow 26 / numpy 2)
set -euo pipefail
module load python/3.11.0 >/dev/null 2>&1; unset PYTHONPATH
source /ibex/user/USER/ra_ms_sap/env_fm126/bin/activate
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
echo "host $(hostname) start $(date -Is)"
/usr/bin/time -f "MAXRSS_KB %M ELAPSED %e" "$@"
echo "end $(date -Is)"
