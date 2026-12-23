#!/bin/bash
# PatchTST post-training chain (run on the IBEX login node; submits jobs only):
#   calibration selection (run_cell, core set) -> full evaluation (fv_cell) -> extract -> analysis -> point accuracy
# usage: bash applied_energy_revision/slurm/ptst_chain.sh <training array job id>
set -euo pipefail
cd /ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot
A=applied_energy_revision
rc=$(sbatch --parsable -J ae_ptst_rc --dependency=afterany:$1 --array=0-33 $A/slurm/ae_array.sbatch $A/configs/tasks_ptst_rc.txt)
fv=$(sbatch --parsable -J ae_ptst_fv --dependency=afterany:$rc --time=10:00:00 --array=0-33 $A/slurm/ae_array.sbatch $A/configs/tasks_ptst_fv.txt)
ex=$(sbatch --parsable -J ae_ext_ptst --dependency=afterany:$fv $A/slurm/ae_cpu.sbatch python $A/scripts/ae_extract.py ptst)
an=$(sbatch --parsable -J ae_an_ptst --dependency=afterok:$ex $A/slurm/ae_cpu.sbatch bash -c "python $A/scripts/ae_analysis.py main ptst && python $A/scripts/ae_analysis.py hetero ptst && python $A/scripts/ae_figdata.py ptst")
pt=$(sbatch --parsable -J ae_point2 --dependency=afterany:$1 $A/slurm/ae_cal.sbatch $A/scripts/ae_point.py)
echo "chain rc=$rc fv=$fv ex=$ex an=$an point=$pt"
