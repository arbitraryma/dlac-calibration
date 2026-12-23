"""rpool's scripts/run_task.py, unchanged, except that the exact simplex solver's precomputed support list
(rpool.core._SUPS, M <= 6) is extended to M <= 9 for the FM-augmented pools (as scripts/nhits_run_task.py did for M = 7).
The solver is exact for any M; for M <= 6 nothing changes.
  python scripts/fm_run_task.py --config configs/P6.yaml --task 0      (run from smart_meter_risk_pooling_novelty/)
"""
import itertools, os, runpy, sys
NOV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, NOV)
import rpool.core as core
for m in (7, 8, 9):
    core._SUPS[m] = [list(c) for r in range(1, m + 1) for c in itertools.combinations(range(m), r)]
sys.argv[0] = os.path.join(NOV, 'scripts', 'run_task.py')
runpy.run_path(sys.argv[0], run_name='__main__')
