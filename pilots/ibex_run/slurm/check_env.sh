#!/bin/bash
# Short interactive check on a compute node:  srun -c 2 --mem=4G -t 00:10:00 bash slurm/check_env.sh
module load python/3.11.0
unset PYTHONPATH   # the module points PYTHONPATH at its own site-packages, which breaks venvs
source /ibex/user/USER/ra_ms_sap/env/bin/activate
hostname
python -c "import lightgbm, sklearn, numpy, pandas, scipy, yaml, matplotlib, joblib; print('lightgbm', lightgbm.__version__, 'sklearn', sklearn.__version__, 'numpy', numpy.__version__)"
