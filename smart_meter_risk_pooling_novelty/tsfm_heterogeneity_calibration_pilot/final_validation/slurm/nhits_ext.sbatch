#!/bin/bash
#SBATCH --job-name=fv_nhext
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --output=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/logs/slurm/%x_%A_%a.out
# N-HiTS for the 12 held-out cells, unchanged fit_nhits.py (read-only use of ../ibex_run code, outputs in THIS project).
# array 0-11: cell (London w0 1 3 4 5 7, Ausgrid w0 1 2 4 5 7); seed $SEED (default 0). STAGES "G Lft" (seed 0) or "G".
set -euo pipefail
OUT=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/results/external/candidates_nhits
LOG=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/logs/nhits_ext
mkdir -p $OUT $LOG
FVS=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/final_validation/scripts
cd /ibex/user/USER/ra_ms_sap/ibex_run
module load python/3.11.0; unset PYTHONPATH; source ../env_dl/bin/activate
CELLS=(ssen:0 ssen:1 ssen:2 ssen:3 ssen:4 ssen:5)
c=${CELLS[$SLURM_ARRAY_TASK_ID]}; ds=${c%%:*}; w=${c##*:}; s=${SEED:-0}
echo "host $(hostname) $ds w$w seed $s stages ${STAGES:-G Lft} start $(date -Is)"; nvidia-smi --query-gpu=name --format=csv,noheader
A="--config /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/final_validation/configs/config_ssen.yaml --dataset $ds --window $w --seed $s --out $OUT"
D=$OUT/${ds}_w${w}_s${s}
[ -f $D/G.npz ] || python $FVS/fit_nhits_fv.py $A --stage G
if [[ "${STAGES:-G Lft}" == *Lft* ]]; then
  for sh in 0 1 2 3; do [ -f $D/Lft_shard0${sh}.npz ] && continue
    NHITS_THREADS=2 python $FVS/fit_nhits_fv.py $A --stage Lft --shard $sh --nshards 4 > $LOG/${ds}_w${w}_s${s}_Lft_${sh}.log 2>&1 & done; wait
fi
python $FVS/fit_nhits_fv.py $A --stage merge
echo "end $(date -Is)"
