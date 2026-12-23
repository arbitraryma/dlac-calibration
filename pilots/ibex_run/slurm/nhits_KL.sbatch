#!/bin/bash
#SBATCH --job-name=nhits_KL
#SBATCH --array=0-11
#SBATCH --constraint=a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
# N-HiTS pilot phase 2 (after the sanity gate): K2,K4,K8, L-ft, L-head, merge for every (dataset, window, seed); task = 6*dataset + 3*window_index + seed.
set -euo pipefail
cd /ibex/user/USER/ra_ms_sap/ibex_run
module load python/3.11.0; unset PYTHONPATH; source ../env_dl/bin/activate
DS=(london ausgrid); declare -A WIN=([london]="2 6" [ausgrid]="3 6")
ds=${DS[$((SLURM_ARRAY_TASK_ID / 6))]}; ws=(${WIN[$ds]})
w=${ws[$(((SLURM_ARRAY_TASK_ID % 6) / 3))]}; s=$((SLURM_ARRAY_TASK_ID % 3))
echo "host $(hostname) $ds w$w seed $s"
A="--dataset $ds --window $w --seed $s"
D=results/candidates_nhits/${ds}_w${w}_s${s}
for k in K2 K4 K8; do [ -f $D/$k.npz ] || python fit_nhits.py $A --stage $k; done   # resume: skip finished stages
for st in Lft Lhead; do
  for sh in 0 1 2 3; do [ -f $D/${st}_shard0${sh}.npz ] && continue; NHITS_THREADS=2 python fit_nhits.py $A --stage $st --shard $sh --nshards 4 > logs/nhits_${ds}_w${w}_s${s}_${st}_${sh}.log 2>&1 & done; wait
done
python fit_nhits.py $A --stage merge
