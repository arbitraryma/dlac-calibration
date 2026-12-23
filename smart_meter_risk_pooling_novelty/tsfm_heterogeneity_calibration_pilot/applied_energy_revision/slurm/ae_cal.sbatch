#!/bin/bash
#SBATCH --job-name=ae_cal
#SBATCH --partition=batch
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --output=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/applied_energy_revision/logs/%x_%j.out
# calibration env (hcal), usage: sbatch ae_cal.sbatch <script> <args>
set -euo pipefail
source /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/slurm/env.sh
export PYTHONHASHSEED=0
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
echo "host $(hostname) start $(date -Is)"
/usr/bin/time -f "MAXRSS_KB %M ELAPSED %e" python "$@"
echo "end $(date -Is)"
