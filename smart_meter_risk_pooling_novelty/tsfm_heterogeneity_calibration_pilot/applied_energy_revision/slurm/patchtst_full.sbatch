#!/bin/bash
#SBATCH --job-name=ae_ptst
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|rtx2080ti"
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --array=0-16
#SBATCH --output=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/applied_energy_revision/logs/%x_%A_%a.out
# PatchTST (global, stage G only) for the 17 evaluation cells; protocol identical to N-HiTS stage G
# (fit_nhits.py unchanged; model swapped via fit_patchtst_ae.py). Post-confirmatory experiment.
set -euo pipefail
P=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
cd /ibex/user/USER/ra_ms_sap/ibex_run
module load python/3.11.0; unset PYTHONPATH; source ../env_dl/bin/activate
CELLS=(london:0 london:1 london:3 london:4 london:5 london:7 ausgrid:0 ausgrid:1 ausgrid:2 ausgrid:4 ausgrid:5 ausgrid:7 ssen:0 ssen:1 ssen:3 ssen:4 ssen:5)
c=${CELLS[$SLURM_ARRAY_TASK_ID]}; ds=${c%%:*}; w=${c##*:}; s=0
echo "host $(hostname) $ds w$w start $(date -Is)"; nvidia-smi --query-gpu=name --format=csv,noheader
if [ "$ds" == ssen ]; then
  OUT=$P/applied_energy_revision/results/external/candidates_patchtst
  A="--config $P/final_validation/configs/config_ssen.yaml --dataset $ds --window $w --seed $s --out $OUT"
else
  OUT=$P/applied_energy_revision/results/candidates_patchtst
  A="--dataset $ds --window $w --seed $s --out $OUT"
fi
mkdir -p $OUT
D=$OUT/${ds}_w${w}_s${s}
[ -f $D/G.npz ] || python $P/applied_energy_revision/scripts/fit_patchtst_ae.py $A --stage G
python $P/applied_energy_revision/scripts/fit_patchtst_ae.py $A --stage merge
cat $D/G_info.json 2>/dev/null || true
echo "end $(date -Is)"
