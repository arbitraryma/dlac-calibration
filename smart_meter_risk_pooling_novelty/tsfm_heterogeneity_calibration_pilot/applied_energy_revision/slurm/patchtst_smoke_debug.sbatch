#!/bin/bash
#SBATCH --job-name=ae_ptst_smoke
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|rtx2080ti"
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/applied_energy_revision/logs/%x_%j.out
set -euo pipefail
P=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
cd /ibex/user/USER/ra_ms_sap/ibex_run
module load python/3.11.0; unset PYTHONPATH; source ../env_dl/bin/activate
nvidia-smi --query-gpu=name --format=csv,noheader
python -c "import neuralforecast, torch; print('nf', neuralforecast.__version__, 'torch', torch.__version__)"
# smoke: 200 steps, 50 evaluation households, London w0
python $P/applied_energy_revision/scripts/fit_patchtst_ae.py --dataset london --window 0 --seed 0 \
   --out $P/applied_energy_revision/results/candidates_patchtst --stage G --max_steps 200 --n_eval 50
python $P/applied_energy_revision/scripts/fit_patchtst_ae.py --dataset london --window 0 --seed 0 \
   --out $P/applied_energy_revision/results/candidates_patchtst --stage merge --max_steps 200 --n_eval 50
cat $P/applied_energy_revision/results/candidates_patchtst/london_w0_s0_smoke/G_info.json 2>/dev/null || true
