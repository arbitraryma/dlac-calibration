"""Policy B (cost-sensitive quantile) flexibility energies on IBEX (POST HOC). Same decision rule, thresholds, meter
counts, capping and day sums as analysis/overload_alert/scripts/oa_flex.py, applied to the upper bounds of
final_revision/work/policy/base/<cell>/<bb>_p<tau>.npz (fr_cell.py --mode policy). Column 'lev' holds tau.
Output: final_revision/work/policy_flex_day.csv.gz
  --full 1 (POST HOC, 18 Dec): reads the <bb>_p<tau>_full.npz runs (all priced calibrators) instead and writes
  final_revision/work/policy_flex_day_full.csv.gz; tau 0.95 rows are policy A (lev 0.9).
"""
import argparse
import glob, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--full', type=int, default=0); a = ap.parse_args()
    suf = '_full' if a.full else ''
    z = np.load(os.path.join(HERE, 'results', 'external', 'ssen_raw', 'ssen2526.npz'), allow_pickle=True)
    Y = z['Y'].astype(np.float64); D = z['devices'].astype(np.float64)
    pos = {str(f): i for i, f in enumerate(z['ids'])}
    D[~(D > 0)] = np.nan
    N, T = Y.shape
    Ltot = 2 * Y * D
    ff = pd.DataFrame(D.T).ffill().values.T
    dlast = np.full((N, T // 48), np.nan); dlast[:, 1:] = ff[:, 47::48][:, :-1]
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, 'final_revision', 'work', 'policy', 'base', 'ssen_w*', '*.npz'))):
        if f.endswith('_full.npz') != bool(a.full):
            continue
        cell = os.path.basename(os.path.dirname(f))
        bb, tau = os.path.basename(f)[:-4 - len(suf)].rsplit('_p', 1)
        b = np.load(f, allow_pickle=True)
        td = int(b['td']); si = np.array([pos[str(k)] for k in b['ids']])
        L = Ltot[si, td * 48:(td + 28) * 48].reshape(len(si), 28, 48).transpose(1, 0, 2)
        valid = np.isfinite(L)
        cnt = np.repeat(dlast[si, td:td + 28].T[:, :, None], 48, 2)
        Hh = Ltot[si, (td - 28) * 48:td * 48]
        cap = np.nanmax(Hh, axis=1)[None, :, None]
        for q in (95, 99):
            C = np.nanquantile(Hh, q / 100, axis=1)[None, :, None]
            Lv = np.where(valid, L, 0.0)
            R0 = (0.5 * np.maximum(Lv - C, 0) * valid).sum((1, 2))
            for m in [k[2:] for k in b.files if k.startswith('U|')]:
                U = b[f'U|{m}'].astype(np.float64)
                Ukw = 2 * U * np.nan_to_num(cnt, nan=np.inf)
                inf = ~np.isfinite(Ukw)
                Ukw = np.where(inf, np.maximum(cap, C), Ukw)
                al = (Ukw > C) & valid
                F = (0.5 * np.where(al, Ukw - C, 0)).sum((1, 2))
                R = (0.5 * np.maximum(Lv - np.maximum(Ukw, C), 0) * valid).sum((1, 2))
                n = valid.sum((1, 2)); ni = (inf & valid).sum((1, 2))
                for d in range(28):
                    rows.append((bb, float(tau), q, m, cell, d, int(n[d]), F[d], R[d], R0[d], int(ni[d])))
        print(cell, bb, tau, flush=True)
    pd.DataFrame(rows, columns=['bb', 'lev', 'q', 'method', 'cell', 'day', 'n', 'F_kWh', 'R_kWh', 'R0_kWh', 'n_inf']
                 ).to_csv(os.path.join(HERE, 'final_revision', 'work', f'policy_flex_day{suf}.csv.gz'), index=False)


if __name__ == '__main__':
    main()
