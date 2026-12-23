"""Unchanged ../../../ibex_run/fit_nhits.py (training data, architecture, early stopping, L-ft settings), with one
adaptation for the held-out London windows: the FM-pilot 400-household cache that defines London's evaluation set
exists only for the development windows, so the evaluation households (L-ft fine-tuning and output rows) are the
calibration cell's households (results/households/london_w<k>.csv: the 200 FM-pilot households live in the window).
Ausgrid / external: all households, as originally. Run from ../../../ibex_run (config-relative paths)."""
import os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())
import fit_nhits as FN  # noqa: E402
_orig = FN.eval_ids


def eval_ids(cfg, a, ids_all):
    if a.dataset == 'london':
        ev = pd.read_csv(os.path.join(HERE, f'results/households/london_w{a.window}.csv')).id.astype(str).values
        assert set(ev) <= set(str(x) for x in ids_all)
        return ev[:a.n_eval] if a.n_eval else ev
    return _orig(cfg, a, ids_all)


FN.eval_ids = eval_ids
if __name__ == '__main__':
    FN.main()
