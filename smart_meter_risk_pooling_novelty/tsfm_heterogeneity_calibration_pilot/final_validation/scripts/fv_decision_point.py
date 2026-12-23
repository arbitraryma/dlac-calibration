"""Decision study, non-interval arms: newsvendor loss c_u (y - a)+ + c_o (a - y)+ with c_o = 1, c_u = tau / (1 - tau)
(cost ratio c_u:c_o = 1:1, 4:1, 9:1, 19:1 <-> tau = 0.5, 0.8, 0.9, 0.95), in kWh per household half-hour, test days.
  * point: a = point forecast (Track I backbones; the FM median for C2N / TFN), at every tau;
  * rawq: a = the FM's native tau-quantile where it exists (Chronos-2: 0.5 ... 0.95; TimesFM-2.5: 0.5 ... 0.9).
The calibrated arms (upper bound of the (2 tau - 1) interval = tau-quantile) come from fv_cell (key 'dl').
Writes <RES>/fv_dec/<cell>.npz with per-(test day, household) sums: '<bb>|<arm>|<tau>' (28, N)."""
import argparse
import os
import sys
import numpy as np

FV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(FV)
sys.path.insert(0, HERE)
from hcal import cell as CL  # noqa: E402
from hcal.engine import ND  # noqa: E402

TAUS = [0.5, 0.8, 0.9, 0.95]
BBS = ['F01', 'F03', 'F05', 'F06', 'F07a', 'F07m', 'F08', 'AV-P0', 'AV-P3', 'AV-P6', 'AV-P2', 'AV-P7']


def loss(a, y, tau):
    cu = tau / (1 - tau)
    return cu * np.maximum(y - a, 0) + np.maximum(a - y, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True)
    a = ap.parse_args()
    ds, w = a.cell.split('_w')
    c = CL.load_cell(ds, int(w))
    sd, mu = c['sd_load'][None, :, None, None], c['mean_load'][None, :, None, None]
    Y = c['Y']                                               # (ND, N, S, H) standardised
    te = slice(28, ND)
    ykwh = (Y * sd + mu)[te]
    out = {}
    for bb in BBS:
        if bb not in c['err']:
            continue
        yhat = (Y - c['err'][bb]) * sd + mu
        for t in TAUS:
            out[f'{bb}|point|{t}'] = loss(yhat[te], ykwh, t).sum((2, 3)).astype(np.float32)
    for bb, m in (('C2N', 'chronos2'), ('TFN', 'timesfm25')):
        lv, Zq = c['nq'][m]
        med = Zq[..., lv.index(0.5)] * sd + mu
        for t in TAUS:
            out[f'{bb}|point|{t}'] = loss(med[te], ykwh, t).sum((2, 3)).astype(np.float32)
            if round(t, 2) in lv:
                q = Zq[..., lv.index(round(t, 2))] * sd + mu
                out[f'{bb}|rawq|{t}'] = loss(q[te], ykwh, t).sum((2, 3)).astype(np.float32)
                out[f'{bb}|rawq_cross|{t}'] = np.float32((np.diff(Zq, axis=-1) < -1e-9).mean())
    od = os.path.join(HERE, CL.RES, 'fv_dec')
    os.makedirs(od, exist_ok=True)
    np.savez_compressed(os.path.join(od, f'{a.cell}.npz'), **out)
    print(a.cell, len(out), 'arrays')


if __name__ == '__main__':
    main()
