#!/bin/bash
#SBATCH --job-name=fm_gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|v100
#SBATCH --time=03:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/slurm/%x_%j.out
# usage: sbatch slurm/fm_gpu.sbatch "<fm_infer args>" ["<fm_infer args>" ...]   (runs each arg set in turn)
set -euo pipefail
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/foundation_model_adaptive_combination_pilot
module load python/3.11.0 >/dev/null 2>&1; unset PYTHONPATH
source /ibex/user/USER/ra_ms_sap/env_fm126/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/ibex/user/USER/ra_ms_sap/fm_ckpt/hf_home OMP_NUM_THREADS=8
echo "host $(hostname) start $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv
for args in "$@"; do
  echo "=== python scripts/fm_infer.py $args"
  python scripts/fm_infer.py $args
done
nvidia-smi --query-gpu=name,memory.used --format=csv
echo "end $(date -Is)"
