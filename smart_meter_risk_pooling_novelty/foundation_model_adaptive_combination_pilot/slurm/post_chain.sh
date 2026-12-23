#!/bin/bash
# summarize -> diagnostics -> UQ (4 cells) -> UQ tables; usage: bash slurm/post_chain.sh <eval_jobid>
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/foundation_model_adaptive_combination_pilot
s=$(sbatch --parsable --dependency=afterok:$1 --job-name=fm_sum --time=02:00:00 --cpus-per-task=8 --mem=96G slurm/cpu_small.sbatch python scripts/fm_summarize.py)
d=$(sbatch --parsable --dependency=afterok:$s --job-name=fm_diag --time=02:00:00 --cpus-per-task=8 --mem=96G slurm/cpu_small.sbatch python scripts/fm_diag.py)
u=""
for t in london_w2 london_w6 ausgrid_w3 ausgrid_w6; do
  u="$u:$(sbatch --parsable --dependency=afterok:$s --job-name=fm_uq_$t --time=06:00:00 --cpus-per-task=8 --mem=128G slurm/cpu_small.sbatch python scripts/fm_uq.py --tag $t)"
done
us=$(sbatch --parsable --dependency=afterok$u --job-name=fm_uqsum --mem=32G slurm/cpu_small.sbatch python scripts/fm_uq_summarize.py)
echo "sum $s diag $d uq ${u#:} uqsum $us"
