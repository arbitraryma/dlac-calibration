#!/bin/bash
#SBATCH --job-name=flv_nhits
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --time=16:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --output=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/full_london_validation/logs/slurm/%x_%A_%a.out
# array 0-5: London w0 1 3 4 5 7; seed 0; stages G then Lft (8 shards on one GPU), then merge.
set -euo pipefail
F=/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot/full_london_validation
OUT=$F/results/candidates_nhits; LOG=$F/logs/nhits; mkdir -p $OUT $LOG
cd /ibex/user/USER/ra_ms_sap/ibex_run
module load python/3.11.0; unset PYTHONPATH; source ../env_dl/bin/activate
W=(0 1 3 4 5 7); w=${W[$SLURM_ARRAY_TASK_ID]}; s=0
echo "host $(hostname) london w$w start $(date -Is)"; nvidia-smi --query-gpu=name --format=csv,noheader
A="--dataset london --window $w --seed $s --out $OUT"; D=$OUT/london_w${w}_s${s}
[ -f $D/G.npz ] || /usr/bin/time -f "G MAXRSS_KB %M ELAPSED %e" python $F/scripts/flv_fit_nhits.py $A --stage G
for sh in 0 1 2 3 4 5 6 7; do [ -f $D/Lft_shard0${sh}.npz ] && continue
  NHITS_THREADS=2 python $F/scripts/flv_fit_nhits.py $A --stage Lft --shard $sh --nshards 8 > $LOG/w${w}_Lft_${sh}.log 2>&1 & done; wait
python $F/scripts/flv_fit_nhits.py $A --stage merge
echo "end $(date -Is)"
