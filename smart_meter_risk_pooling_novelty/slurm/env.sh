# sourced by every sbatch script
module load python/3.11.0
unset PYTHONPATH
source /ibex/user/USER/ra_ms_sap/env/bin/activate
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
cd "${RPOOL_ROOT:-/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty}"
