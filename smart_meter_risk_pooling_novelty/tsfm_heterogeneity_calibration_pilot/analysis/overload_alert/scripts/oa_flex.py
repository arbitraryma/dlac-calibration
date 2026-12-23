"""DSO flexibility cost case (POST-CONFIRMATORY, added 17 Dec 2026 after the overload-alert analysis).

Decision rule, per feeder and test half-hour (same alert rule as oa_reduce.py, main setting: count_fc = last observed
count, threshold C = q-quantile of the 28 pre-test days, q = 95 / 99):
  if U_kW > C  -> the DSO procures day-ahead flexibility (demand turn-down) of power U_kW - C for the half-hour,
                  i.e. energy F = 0.5 h * (U_kW - C)                               [kWh]
  the delivered turn-down lowers the actual load to L - (U_kW - C)+, so the residual overload energy is
                  R = 0.5 h * max(L - max(U_kW, C), 0)                             [kWh]
  never-alert baseline: R0 = 0.5 h * max(L - C, 0), F0 = 0.
Infinite upper bounds are capped at the feeder's pre-test maximum load (their share is reported).
Prices are applied in oa_flex_analyze.py (local); this script only writes day-level energy sums.

Output: work/flex_day.csv.gz  (bb, lev, q, method, cell, day, n, F_kWh, R_kWh, R0_kWh, n_inf)
"""
import glob, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OA = os.path.join(HERE, 'analysis', 'overload_alert')
BND = os.path.join(OA, 'work', 'bounds')


def main():
    z = np.load(os.path.join(HERE, 'results', 'external', 'ssen_raw', 'ssen2526.npz'), allow_pickle=True)
    Y = z['Y'].astype(np.float64); D = z['devices'].astype(np.float64)
    pos = {str(f): i for i, f in enumerate(z['ids'])}
    D[~(D > 0)] = np.nan
    N, T = Y.shape
    Ltot = 2 * Y * D
    ff = pd.DataFrame(D.T).ffill().values.T
    dlast = np.full((N, T // 48), np.nan); dlast[:, 1:] = ff[:, 47::48][:, :-1]
    rows = []
    for f in sorted(glob.glob(os.path.join(BND, 'ssen_w*', '*.npz'))):
        cell = os.path.basename(os.path.dirname(f)); bb, lev = os.path.basename(f)[:-4].rsplit('_', 1)
        b = np.load(f, allow_pickle=True)
        td = int(b['td']); si = np.array([pos[str(k)] for k in b['ids']])
        sl = slice(td * 48, (td + 28) * 48)
        L = Ltot[si, sl].reshape(len(si), 28, 48).transpose(1, 0, 2)
        valid = np.isfinite(L)
        cnt = np.repeat(dlast[si, td:td + 28].T[:, :, None], 48, 2)
        H = Ltot[si, (td - 28) * 48:td * 48]
        cap = np.nanmax(H, axis=1)[None, :, None]
        for q in (95, 99):
            C = np.nanquantile(H, q / 100, axis=1)[None, :, None]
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
                    rows.append((bb, float(lev), q, m, cell, d, int(n[d]), F[d], R[d], R0[d], int(ni[d])))
        print(cell, bb, lev, flush=True)
    pd.DataFrame(rows, columns=['bb', 'lev', 'q', 'method', 'cell', 'day', 'n', 'F_kWh', 'R_kWh', 'R0_kWh', 'n_inf']
                 ).to_csv(os.path.join(OA, 'work', 'flex_day.csv.gz'), index=False)


if __name__ == '__main__':
    main()
