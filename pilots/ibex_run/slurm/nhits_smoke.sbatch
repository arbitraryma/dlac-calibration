#!/bin/bash
#SBATCH --job-name=nhits_smoke
#SBATCH --constraint=a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/nhits_smoke_%j.out
# N-HiTS strong-candidates pilot: smoke test (London w2, seed 0, 50 evaluation households, G/K at 100 steps)
cd /ibex/user/USER/ra_ms_sap/ibex_run
module load python/3.11.0; unset PYTHONPATH; source ../env_dl/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
set -e
A="--dataset london --window 2 --seed 0 --n_eval 50"
/usr/bin/time -f "G wall %e s" python fit_nhits.py $A --stage G --max_steps 100
/usr/bin/time -f "K2 wall %e s" python fit_nhits.py $A --stage K2 --max_steps 100
for P in 1 4; do
  t=$(date +%s)
  for s in $(seq 0 $((P-1))); do NHITS_THREADS=2 python fit_nhits.py $A --stage Lft --shard $s --nshards $P > logs/nhits_smoke_Lft_p${P}_$s.log 2>&1 & done; wait
  echo "Lft with $P parallel processes: $(( $(date +%s) - t )) s for 50 households"
done
t=$(date +%s)
for s in 0 1 2 3; do python fit_nhits.py $A --stage Lhead --shard $s --nshards 4 > logs/nhits_smoke_Lhead_$s.log 2>&1 & done; wait
echo "Lhead with 4 parallel processes: $(( $(date +%s) - t )) s"
tail -n 4 logs/nhits_smoke_L*_0.log
python fit_nhits.py $A --stage merge
