#!/bin/bash
# Build the Python env on IBEX (login node): bash slurm/make_env.sh
set -euo pipefail
module load python/3.11.0
unset PYTHONPATH   # the module points PYTHONPATH at its own site-packages, which breaks venvs
python -m venv /ibex/user/USER/ra_ms_sap/env
source /ibex/user/USER/ra_ms_sap/env/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt
pip freeze > requirements.lock.txt
