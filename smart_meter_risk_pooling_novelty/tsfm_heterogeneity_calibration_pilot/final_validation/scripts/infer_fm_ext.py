"""External validation: zero-shot FM inference with the unchanged frozen wrappers of
../../../foundation_model_adaptive_combination_pilot/scripts/fm_infer.py (same checkpoints/revisions, context 84 days,
56 origins). Only the data source differs: the SSEN config (final_validation/configs/config_ssen.yaml), all live
feeders. Outputs under this project: results/fm_raw/<model>_ssen_w<k>_pilot.npz
  python final_validation/scripts/infer_fm_ext.py --model chronos2 --dataset ssen --window 0"""
import os, sys
import numpy as np
FVS = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(os.path.dirname(FVS))
OLD = os.path.join(os.path.dirname(HERE), 'foundation_model_adaptive_combination_pilot')
sys.path.insert(0, os.path.join(OLD, 'scripts'))
import fm_infer as F  # noqa: E402
CFG = os.path.join(HERE, 'final_validation/configs/config_ssen.yaml')


def window_data(ds, w, hh):
    cfg = F.load_config(CFG)
    dc = cfg['datasets'][ds]
    Y, ids, temp, off, dow, t0 = F.load(dc['npz'], dc['temp'], dc['hol'])
    ids = np.array([str(x) for x in ids])
    W = cfg['windows']; td = F.test_days(cfg)[w]; ts = td * F.DAY
    v0 = ts - W['val_days'] * F.DAY; tr0 = v0 - W['train_days'] * F.DAY; c1 = ts + W['test_days'] * F.DAY
    keep = F.live_mask(Y, [slice(tr0, v0), slice(v0, ts), slice(ts, c1)])
    Y, ids = Y[keep].astype(np.float64), ids[keep]
    m = Y[:, tr0:v0].mean(1); sd = Y[:, tr0:v0].std(1) + 1e-6
    return dict(Y=Y, ids=ids, m=m, sd=sd, v0=v0, tr0=tr0, td=td, t0=t0, off=off, dow=dow)


F.window_data = window_data
F.HERE = HERE
if __name__ == '__main__':
    sys.argv += ['--hh', 'pilot']
    F.main()
