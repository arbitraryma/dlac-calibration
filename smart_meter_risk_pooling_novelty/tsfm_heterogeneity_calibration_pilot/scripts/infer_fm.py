"""Zero-shot FM inference for the calibration project's additional windows. Reuses the frozen model wrappers of
../foundation_model_adaptive_combination_pilot/scripts/fm_infer.py unchanged (same checkpoints, revisions, API
settings, context 84 days, 56 origins); only the household list and the output directory differ:
  London: the FM pilot's 200 stratified households that are live in the window; Ausgrid: all live households.
  python scripts/infer_fm.py --model chronos2 --dataset london --window 0
-> results/fm_raw/<model>_<dataset>_w<k>_pilot.npz (+ _info.json), results/households/<dataset>_w<k>.csv
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = os.path.join(os.path.dirname(HERE), 'foundation_model_adaptive_combination_pilot')
sys.path.insert(0, os.path.join(OLD, 'scripts'))
import fm_infer as F  # noqa: E402

_orig_window_data = F.window_data


def window_data(ds, w, hh):
    """Same as fm_infer.window_data, household list = pilot list (London) or all (Ausgrid), restricted to live ids."""
    d_all = _orig_window_data(ds, w, 'all')                     # all live households of the window, same scaling
    ids = np.asarray(d_all['ids']).astype(str)
    if ds == 'london':
        pil = pd.read_csv(os.path.join(OLD, 'results/selected_households_london.csv')).id.astype(str).values
        keep = np.isin(ids, pil)
    else:
        keep = np.ones(len(ids), bool)
    out = dict(d_all)
    for k in ('Y', 'm', 'sd'):
        out[k] = d_all[k][keep]
    out['ids'] = ids[keep]
    os.makedirs(os.path.join(HERE, 'results/households'), exist_ok=True)
    pd.DataFrame(dict(id=out['ids'])).to_csv(os.path.join(HERE, f'results/households/{ds}_w{w}.csv'), index=False)
    return out


F.window_data = window_data
F.HERE = HERE                                                   # outputs under this project only
if __name__ == '__main__':
    sys.argv += ['--hh', 'pilot']        # = FM-pilot convention: London pilot set (live), Ausgrid all live
    F.main()
