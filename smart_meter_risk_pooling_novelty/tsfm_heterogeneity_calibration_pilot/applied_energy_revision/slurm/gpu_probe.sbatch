#!/bin/bash
#SBATCH --job-name=ae_gprobe
#SBATCH --gres=gpu:1
#SBATCH --constraint=v100
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/applied_energy_revision/logs/%x_%j.out
cd /ibex/user/USER/ra_ms_sap/ibex_run
module load python/3.11.0; unset PYTHONPATH; source ../env_dl/bin/activate
nvidia-smi --query-gpu=name --format=csv,noheader
python -c "import torch; print(torch.cuda.get_arch_list()); x=torch.randn(64,64,device='cuda'); print('ok', float((x@x).sum()))"
