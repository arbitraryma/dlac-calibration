#!/bin/bash
# Submit stage 1 (16-task array) and the dependent stage-2/summary job. Run from ibex_run/ on the login node.
set -euo pipefail
mkdir -p logs results
J1=$(sbatch --parsable slurm/stage1.sbatch)
J2=$(sbatch --parsable --dependency=afterok:${J1} slurm/stage2.sbatch)
echo "stage1 array: $J1   stage2: $J2"
