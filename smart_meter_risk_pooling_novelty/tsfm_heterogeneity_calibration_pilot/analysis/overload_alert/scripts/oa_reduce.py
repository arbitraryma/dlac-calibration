"""Overload-alert analysis (POST-CONFIRMATORY), Phase 2b: alerts, events and day-level contingency counts.

Inputs: work/bounds/<cell>/<bb>_<lev>.npz (oa_bounds.py) and the frozen SSEN panel results/external/ssen_raw/ssen2526.npz.
Definitions (feeder i, window w, test half-hour):
  total load        L = 2 * (kWh per meter) * (actual active-meter count)                [kW]
  forecast total    U_kW = 2 * U * count_fc;  count_fc = last observed count at or before 23:30 UTC of day k-1
                    (sensitivity 'oracle': the actual count of the half-hour; not available at forecast time)
  capacity proxy    C = q-quantile (q = 0.95, 0.99) of feeder i's observed L over
                      'pre28'  : the 28 pre-test days of window w (burn-in + calibration, td-28..td-1)
                      'train84': the 84-day backbone training history (td-112..td-29)
                    computed from pre-test observations only.
  event             L > C;  alert  U_kW > C (+inf upper bound -> alert)
Gap-filled half-hours (no observed count, so no observed total) are excluded.

Output: work/counts_day.csv.gz   day-level counts by category (all, evening peak / other, disagreement decile)
        work/counts_feeder.csv.gz feeder-level counts (count_fc = last), summed over windows and test days
        results/thresholds.csv     threshold summaries;  results/alignment_check.json
"""
import glob, json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OA = os.path.join(HERE, 'analysis', 'overload_alert')
BND = os.path.join(OA, 'work', 'bounds')
PEAK = np.zeros(48, bool); PEAK[32:40] = True              # 16:00-19:59 UTC (evening peak)


def main():
    z = np.load(os.path.join(HERE, 'results', 'external', 'ssen_raw', 'ssen2526.npz'), allow_pickle=True)
    Y = z['Y'].astype(np.float64); D = z['devices'].astype(np.float64)
    ids_all = np.array([str(x) for x in z['ids']])
    pos = {f: i for i, f in enumerate(ids_all)}
    D[~(D > 0)] = np.nan
    N, T = Y.shape
    Ltot = 2 * Y * D                                          # kW, NaN where count unobserved
    ff = pd.DataFrame(D.T).ffill().values.T
    dlast = np.full((N, T // 48), np.nan); dlast[:, 1:] = ff[:, 47::48][:, :-1]
    rows_day, rows_fd, thr_rows, align = [], [], [], {}
    files = sorted(glob.glob(os.path.join(BND, 'ssen_w*', '*.npz')))
    for f in files:
        cell = os.path.basename(os.path.dirname(f)); bb, lev = os.path.basename(f)[:-4].rsplit('_', 1)
        b = np.load(f, allow_pickle=True)
        td = int(b['td']); ids = [str(x) for x in b['ids']]
        si = np.array([pos[k] for k in ids])
        sl = slice(td * 48, (td + 28) * 48)
        L = Ltot[si, sl].reshape(len(si), 28, 48).transpose(1, 0, 2)          # (28, N, 48)
        valid = np.isfinite(L)
        yk = Y[si, sl].reshape(len(si), 28, 48).transpose(1, 0, 2)
        align[f'{cell}/{bb}_{lev}'] = float(np.abs(b['ykwh'] - yk).max())       # per-meter outcome alignment
        cnt = {'last': np.repeat(dlast[si, td:td + 28].T[:, :, None], 48, 2),
               'oracle': D[si, sl].reshape(len(si), 28, 48).transpose(1, 0, 2)}
        dec = b['dec'].astype(int)
        thr = {}
        for src, (a0, a1) in (('pre28', (td - 28, td)), ('train84', (td - 112, td - 28))):
            H = Ltot[si, a0 * 48:a1 * 48]
            for q in (95, 99):
                thr[(src, q)] = np.nanquantile(H, q / 100, axis=1)                 # (N,)
                if bb == 'F01' and lev == '0.9':
                    thr_rows.append(dict(cell=cell, src=src, q=q, median_C=float(np.median(thr[(src, q)])),
                                         median_ratio_C_to_test_max=float(np.median(
                                             thr[(src, q)] / np.nanmax(L, (0, 2))))))
        meths = [k[2:] for k in b.files if k.startswith('U|')]
        for (src, q), C in thr.items():
            Cb = C[None, :, None]
            ev = (L > Cb) & valid
            for cn, cv in cnt.items():
                if cn == 'oracle' and src != 'pre28':
                    continue
                for m in meths:
                    U = b[f'U|{m}'].astype(np.float64)
                    al = ((2 * U * np.nan_to_num(cv, nan=np.inf)) > Cb) & valid       # inf*... -> alert
                    al |= np.isposinf(U) & valid
                    hit, fa, mi = al & ev, al & ~ev, ~al & ev
                    base = dict(bb=bb, lev=float(lev), src=src, q=q, cnt=cn, method=m, cell=cell)
                    cats = [('all', 0, np.ones_like(dec, bool))]
                    if cn == 'last':
                        cats += [('peak', 1, np.broadcast_to(PEAK, dec.shape)),
                                 ('peak', 0, np.broadcast_to(~PEAK, dec.shape))]
                        cats += [('dec', k, dec == k) for k in range(10)]
                    for ct, cv_, msk in cats:
                        s = lambda x: (x & msk).sum((1, 2))
                        n, e_, a_, h_, f_, m_ = s(valid), s(ev), s(al), s(hit), s(fa), s(mi)
                        for d in range(28):
                            rows_day.append((bb, float(lev), src, q, cn, m, cell, ct, cv_, d,
                                             n[d], e_[d], a_[d], h_[d], f_[d], m_[d]))
                    if cn == 'last':
                        V = [x.sum((0, 2)) for x in (valid, ev, al, hit, fa, mi)]
                        for i, fid in enumerate(ids):
                            rows_fd.append((bb, float(lev), src, q, m, cell, fid) + tuple(int(v[i]) for v in V))
        print(cell, bb, lev, len(rows_day), flush=True)
    cols = ['bb', 'lev', 'src', 'q', 'cnt', 'method', 'cell']
    dd = pd.DataFrame(rows_day, columns=cols + ['cat_type', 'cat', 'day', 'n', 'ev', 'al', 'hit', 'fa', 'miss'])
    dd.to_csv(os.path.join(OA, 'work', 'counts_day.csv.gz'), index=False)
    fd = pd.DataFrame(rows_fd, columns=['bb', 'lev', 'src', 'q', 'method', 'cell', 'feeder', 'n', 'ev', 'al', 'hit',
                                        'fa', 'miss'])
    fd = fd.groupby(['bb', 'lev', 'src', 'q', 'method', 'feeder'], as_index=False)[
        ['n', 'ev', 'al', 'hit', 'fa', 'miss']].sum()
    fd.to_csv(os.path.join(OA, 'work', 'counts_feeder.csv.gz'), index=False)
    os.makedirs(os.path.join(OA, 'results'), exist_ok=True)
    pd.DataFrame(thr_rows).to_csv(os.path.join(OA, 'results', 'thresholds.csv'), index=False)
    json.dump(dict(max_abs_kwh_per_meter_mismatch=max(align.values()), per_task=align),
              open(os.path.join(OA, 'results', 'alignment_check.json'), 'w'), indent=1)
    print('alignment max', max(align.values()), 'rows', len(dd), len(fd))


if __name__ == '__main__':
    main()
