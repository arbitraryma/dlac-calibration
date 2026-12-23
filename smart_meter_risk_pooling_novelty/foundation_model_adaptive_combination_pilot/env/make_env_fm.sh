#!/bin/bash
# Isolated venv for the FM pilot (login node: pip install only, no compute). Pinned versions.
set -euo pipefail
cd /ibex/user/USER/ra_ms_sap
module load python/3.11.0; unset PYTHONPATH
python -m venv env_fm
source env_fm/bin/activate
export PIP_CACHE_DIR=/ibex/user/USER/pip-cache
pip install -q --upgrade pip==25.3
# torch 2.11.0 cu128 (same build as env_dl; no V100 kernels -> A100 only)
pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -q "chronos-forecasting==3.0.0" "timesfm[torch]==3.0.2" pandas pyarrow scipy pyyaml
pip freeze > env_fm_freeze.txt
python -c "import torch, chronos, timesfm, transformers; print(torch.__version__, chronos.__version__ if hasattr(chronos,'__version__') else '?', transformers.__version__); print([x for x in dir(timesfm) if 'TimesFM' in x])"
