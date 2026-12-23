#!/bin/bash
#SBATCH --job-name=fm_noT
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --array=0-3
#SBATCH --output=logs/slurm/%x_%A_%a.out
set -euo pipefail
source /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/slurm/env.sh
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/foundation_model_adaptive_combination_pilot
C=("london 2" "london 6" "ausgrid 3" "ausgrid 6"); set -- ${C[$SLURM_ARRAY_TASK_ID]}
echo "host $(hostname) $1 w$2 start $(date -Is)"
python scripts/fit_candidates_noT.py --dataset $1 --window $2 --n-jobs 16
echo "end $(date -Is)"
