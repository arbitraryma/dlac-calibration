"""run_task.py unchanged, except that the exact simplex solver's support list (rpool.core._SUPS, precomputed for
M <= 6) is extended to M <= 10 (lgbm-only / all-10 candidate sets, docs/10). The solver is exact for any M;
for M <= 6 nothing changes (checked bit-for-bit in slurm/sboa/prep.sbatch).
  python scripts/run_task_bigM.py --config configs/sboa/expl_all10.yaml --task 1
"""
import itertools, os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rpool.core as core
for M in range(7, 11):
    core._SUPS[M] = [list(c) for r in range(1, M + 1) for c in itertools.combinations(range(M), r)]
sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_task.py')
runpy.run_path(sys.argv[0], run_name='__main__')
