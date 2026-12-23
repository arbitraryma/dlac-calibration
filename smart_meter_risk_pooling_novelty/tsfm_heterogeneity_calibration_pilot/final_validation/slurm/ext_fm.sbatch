#!/bin/bash
#SBATCH --job-name=fv_extfm
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/logs/slurm/%x_%A_%a.out
# array 0-11: model (chronos2 0-5, timesfm25 6-11) x window; frozen checkpoints, offline
set -euo pipefail
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
module load python/3.11.0 >/dev/null 2>&1; unset PYTHONPATH
source /ibex/user/USER/ra_ms_sap/env_fm126/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/ibex/user/USER/ra_ms_sap/fm_ckpt/hf_home OMP_NUM_THREADS=8
M=(chronos2 timesfm25); m=${M[$((SLURM_ARRAY_TASK_ID / 6))]}; w=$((SLURM_ARRAY_TASK_ID % 6))
echo "host $(hostname) $m w$w start $(date -Is)"; nvidia-smi --query-gpu=name --format=csv,noheader
python final_validation/scripts/infer_fm_ext.py --model $m --dataset ssen --window $w
echo "end $(date -Is)"
