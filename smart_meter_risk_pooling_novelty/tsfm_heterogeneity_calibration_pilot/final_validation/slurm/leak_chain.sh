#!/bin/bash
set -euo pipefail
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
python final_validation/scripts/leak_prepare.py temps
s1=$(sbatch --parsable -J leak_s1 --time=03:00:00 --cpus-per-task=8 --array=0-11 slurm/array.sbatch final_validation/configs/tasks_leak_stage1.txt)
sg=$(sbatch --parsable -J leak_sg --dependency=afterok:$s1 --time=01:00:00 slurm/cpu.sbatch python final_validation/scripts/leak_prepare.py singles)
rc=$(sbatch --parsable -J leak_rc --dependency=afterok:$sg --export=ALL,HCAL_RESULTS=results/leak --time=06:00:00 --array=0-59%30 slurm/array.sbatch final_validation/configs/tasks_leak_rc.txt)
fv=$(sbatch --parsable -J leak_fv --dependency=afterok:$rc --export=ALL,HCAL_RESULTS=results/leak --time=10:00:00 --array=0-59%30 slurm/array.sbatch final_validation/configs/tasks_leak_fv.txt)
echo "leak chain $s1 $sg $rc $fv"
