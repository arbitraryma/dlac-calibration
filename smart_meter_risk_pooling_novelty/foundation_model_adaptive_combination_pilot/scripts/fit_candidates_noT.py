"""Operationally feasible stage-1 refit (EXPERIMENTAL_DESIGN.md §4): the existing Ridge/linear + LightGBM candidates
with the realised temperature replaced by the constant 11.0 that prep_ausgrid.py uses for "no temperature", so the
two temperature features are constant (tz = 0, tz^2 - 1 = -1). Everything else is fit_candidates.py unchanged
(imported, not copied). Output: results/candidates_noT/<dataset>_w<k>.npz (stage-1 layout).
  python scripts/fit_candidates_noT.py --dataset london --window 2
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IBEX_RUN = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'ibex_run')
sys.path.insert(0, IBEX_RUN)
import fit_candidates as fc  # noqa: E402

_load = fc.load


def load_noT(*a, **k):
    Y, ids, temp, off, dow, t0 = _load(*a, **k)
    return Y, ids, np.full_like(temp, 11.0), off, dow, t0


fc.load = load_noT
args = sys.argv[1:]
ds = args[args.index('--dataset') + 1]; w = args[args.index('--window') + 1]
out = os.path.join(HERE, 'results', 'candidates_noT', f'{ds}_w{w}.npz')
os.makedirs(os.path.dirname(out), exist_ok=True)
os.chdir(IBEX_RUN)
sys.argv = ['fit_candidates.py'] + args + ['--out', out]
fc.main()
