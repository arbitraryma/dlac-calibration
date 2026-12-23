"""N-HiTS for all London households (protocol §11, Stage 4, config B only): the unchanged
../../../ibex_run/fit_nhits.py (training data = all households of the stage-1 file, architecture, early stopping,
L-ft settings) with the evaluation set = ALL households of the window instead of the 200-household subset.
The G stage retrains G on the same full training set (the original script trains and predicts in one
cross_validation call, so the saved model cannot predict new rows without refitting); the overlap with the
200-household cache is compared in T20. Run from ../../../ibex_run (config-relative paths)."""
import os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
import fit_nhits as FN  # noqa: E402


def eval_ids(cfg, a, ids_all):
    ev = np.array([str(x) for x in ids_all])
    return ev[:a.n_eval] if a.n_eval else ev


FN.eval_ids = eval_ids
if __name__ == '__main__':
    FN.main()
