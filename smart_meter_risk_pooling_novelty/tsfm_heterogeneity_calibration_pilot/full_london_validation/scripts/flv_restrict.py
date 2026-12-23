"""Separation of effects (a): restrict full-population calibration outputs to the original 200 households.

Calibration was fitted on the full population; only the evaluation population is restricted.
Per-household arrays (28, N) are column-subset; household-aggregated stratum arrays (s_*, nstrat|*)
cannot be restricted and are dropped, so SCE is not available for the restricted results
(fv_aggregate is then run with --strata 0 and reports RMSCE/coverage/IS/width only).

usage: flv_restrict.py --src cfgA --dst cfgA_r200
Writes only under results/<dst>; never touches the source.
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd

FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    a = ap.parse_args()
    src, dst = os.path.join(FLV, 'results', a.src), os.path.join(FLV, 'results', a.dst)
    rows = []
    for f in sorted(glob.glob(os.path.join(src, 'fv', 'london_w*', '*.npz'))):
        cell = os.path.basename(os.path.dirname(f))
        w = int(cell.split('_w')[1])
        sg = np.load(os.path.join(src, 'cache_pools', f'singles_london_w{w}.npz'), allow_pickle=True)
        ids = np.array([str(x) for x in sg['ids']])
        keep = pd.read_csv(os.path.join(FLV, 'configs', 'nested', f'london_w{w}_n200.csv')).id.astype(str).values
        pos = {k: i for i, k in enumerate(ids)}
        r = np.array([pos[k] for k in keep])
        z = np.load(f)
        N = len(ids)
        out = {}
        for k in z.files:
            if k.startswith('nstrat') or '|s_' in k:
                continue
            v = z[k]
            if v.ndim == 2 and v.shape[1] == N:
                out[k] = v[:, r]
            elif v.ndim == 1 and v.shape[0] == N:
                out[k] = v[r]
            elif v.ndim == 0:
                out[k] = v
            else:
                raise ValueError((f, k, v.shape))
        od = os.path.join(dst, 'fv', cell)
        os.makedirs(od, exist_ok=True)
        of = os.path.join(od, os.path.basename(f))
        assert not os.path.exists(of), of
        np.savez_compressed(of, **out)
        rows.append(dict(cell=cell, file=os.path.basename(f), N_full=N, N_kept=len(r)))
    os.makedirs(os.path.join(dst, 'tables'), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(dst, 'tables', 'restrict_manifest.csv'), index=False)
    print('restricted', len(rows), 'files ->', dst)


if __name__ == '__main__':
    main()
