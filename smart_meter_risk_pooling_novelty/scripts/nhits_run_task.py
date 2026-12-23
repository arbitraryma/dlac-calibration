"""N-HiTS pilot: run_task.py unchanged, except that the exact simplex solver's support list (rpool.core._SUPS,
precomputed for M <= 6) is extended to M = 7 for set C. The solver is exact for any M; for M <= 6 nothing changes.
  python scripts/nhits_run_task.py --config configs/nhits/C_s0.yaml --task 0
"""
import itertools, os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rpool.core as core
core._SUPS[7] = [list(c) for r in range(1, 8) for c in itertools.combinations(range(7), r)]
sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_task.py')
runpy.run_path(sys.argv[0], run_name='__main__')
