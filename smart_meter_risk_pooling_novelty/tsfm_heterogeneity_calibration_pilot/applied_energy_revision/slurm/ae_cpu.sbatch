#!/bin/bash
#SBATCH --job-name=ae_cpu
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --output=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/applied_energy_revision/logs/%x_%j.out
# usage: sbatch applied_energy_revision/slurm/ae_cpu.sbatch <command ...>
set -euo pipefail
module load python/3.11.0 >/dev/null 2>&1; unset PYTHONPATH
source /ibex/user/USER/ra_ms_sap/env_fm126/bin/activate
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
echo "host $(hostname) start $(date -Is)"
/usr/bin/time -f "MAXRSS_KB %M ELAPSED %e" "$@"
echo "end $(date -Is)"
