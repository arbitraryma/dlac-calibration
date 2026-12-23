#!/bin/bash
# runs after external N-HiTS: build singles/pools, then submit rpool -> run_cell -> fv_cell for SSEN
set -euo pipefail
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
python final_validation/scripts/fv_prepare.py ext
n=$(($(wc -l < configs/fv_tasks_rpool_ext.txt) - 1))
rp=$(sbatch --parsable -J rpool_ext --time=04:00:00 --array=0-$n%40 slurm/array.sbatch configs/fv_tasks_rpool_ext.txt)
rc=$(sbatch --parsable -J rc_ext --dependency=afterok:$rp --time=06:00:00 --array=0-139%40 slurm/array.sbatch final_validation/configs/tasks_rc_ext.txt)
fv=$(sbatch --parsable -J fv_ext --dependency=afterok:$rc --time=10:00:00 --array=0-139%50 slurm/array.sbatch final_validation/configs/tasks_fv_ext.txt)
echo "chain $rp $rc $fv"
