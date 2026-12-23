#!/bin/bash
#SBATCH --job-name=flv_fm
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|v100
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=logs/slurm/%x_%j.out
# usage: sbatch slurm/fm_gpu.sbatch <model> <window>   (run from full_london_validation/)
set -euo pipefail
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
module load python/3.11.0 >/dev/null 2>&1; unset PYTHONPATH
source /ibex/user/USER/ra_ms_sap/env_fm126/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/ibex/user/USER/ra_ms_sap/fm_ckpt/hf_home OMP_NUM_THREADS=8
echo "host $(hostname) start $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv
/usr/bin/time -f "MAXRSS_KB %M ELAPSED %e" python full_london_validation/scripts/infer_fm_full.py --model $1 --dataset london --window $2
echo "end $(date -Is)"
