#!/bin/bash
#SBATCH --job-name=hc_fm
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|v100
#SBATCH --time=02:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/slurm/%x_%j.out
# usage: sbatch slurm/fm_gpu.sbatch "<infer_fm args>" ...   (frozen checkpoints, offline)
set -euo pipefail
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
module load python/3.11.0 >/dev/null 2>&1; unset PYTHONPATH
source /ibex/user/USER/ra_ms_sap/env_fm126/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/ibex/user/USER/ra_ms_sap/fm_ckpt/hf_home OMP_NUM_THREADS=8
echo "host $(hostname) start $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv
for args in "$@"; do echo "=== infer_fm.py $args"; python scripts/infer_fm.py $args; done
echo "end $(date -Is)"
