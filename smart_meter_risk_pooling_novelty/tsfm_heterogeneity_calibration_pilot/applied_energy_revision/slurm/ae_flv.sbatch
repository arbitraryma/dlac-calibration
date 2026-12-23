#!/bin/bash
#SBATCH --job-name=ae_flv
#SBATCH --partition=batch
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --output=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/applied_energy_revision/logs/%x_%j.out
# full-London routing (Config A, all households), exact parallel engine; usage: sbatch ae_flv.sbatch <script> <args>
set -euo pipefail
source /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/slurm/env.sh
export PYTHONHASHSEED=0
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
export FLV_MODE=A FLV_N=all FLV_WORKERS=16
echo "host $(hostname) start $(date -Is)"
/usr/bin/time -f "MAXRSS_KB %M ELAPSED %e" python "$@"
echo "end $(date -Is)"
