"""Figure / table data that need the per-(test day, household) arrays of results/fv (run on IBEX, light CPU).

1. hh_coverage.csv.gz   per household realised coverage (28 test days) per method, 90 % / 80 % (Fig. 3).
2. trajectory.csv       per test day: pooled daily coverage and the SD across households of cumulative coverage (Fig. 6).
3. decision_detail.csv  shortage frequency, mean shortage (kWh), mean excess (kWh), upper-tail miss rate and the
                        household distribution of the per-household decision-loss ratio method / M12 (Section 9.4).
-> results/figdata/fv/
"""
import os
import numpy as np
import pandas as pd

FV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(FV)
RES = os.path.join(HERE, 'results')
GROUPS = {'london': ['london_w0', 'london_w1', 'london_w3', 'london_w4', 'london_w5', 'london_w7'],
          'ausgrid': ['ausgrid_w0', 'ausgrid_w1', 'ausgrid_w2', 'ausgrid_w4', 'ausgrid_w5', 'ausgrid_w7'],
          'ssen': ['ssen_w0', 'ssen_w1', 'ssen_w3', 'ssen_w4', 'ssen_w5']}
BBS = ['F01', 'F03', 'F05', 'F06', 'F07a', 'F07m', 'F08', 'AV-P0', 'AV-P3', 'AV-P6', 'AV-P2', 'AV-P7', 'C2N', 'TFN']
HH_METHODS = ['M01', 'M03', 'M09', 'M12', 'M14', 'M05', 'AgACI', 'M00', 'M04']
DEC_METHODS = ['M00', 'M04', 'M01', 'M03', 'M05', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC+B', 'M09', 'M12', 'M14']
SH = 48
out = os.path.join(RES, 'figdata', 'fv')
os.makedirs(out, exist_ok=True)
hh, tr, dd = [], [], []
for g, cells in GROUPS.items():
    for bb in BBS:
        for lev in (0.9, 0.8):
            per = {}
            for c in cells:
                f = os.path.join(RES, 'fv', c, f'{bb}_{lev}.npz')
                if os.path.exists(f):
                    per[c] = np.load(f)
            if not per:
                continue
            for c, z in per.items():
                for m in HH_METHODS:
                    if f'{m}|mlo' not in z.files:
                        continue
                    miss = (z[f'{m}|mlo'].astype(float) + z[f'{m}|mhi'])             # (28, N)
                    cov = 1 - miss.sum(0) / (28 * SH)
                    hh.append(pd.DataFrame(dict(group=g, cell=c, bb=bb, level=lev, method=m, hh=np.arange(len(cov)),
                                                cov=cov.round(5))))
                    if lev == 0.9:
                        cum = 1 - np.cumsum(miss, 0) / (SH * np.arange(1, 29)[:, None])
                        for d in range(28):
                            tr.append(dict(group=g, cell=c, bb=bb, level=lev, method=m, day=d,
                                           cov_day=1 - miss[d].sum() / (SH * miss.shape[1]),
                                           sd_cum=float(cum[d].std()), rmsce_cum=float(np.sqrt(np.mean((cum[d] - lev) ** 2)))))
            # decision detail pooled over cells
            ref = {c: z['M12|dl'].astype(float).sum(0) for c, z in per.items() if 'M12|dl' in z.files}
            for m in DEC_METHODS:
                cs = [c for c, z in per.items() if f'{m}|dl' in z.files]
                if not cs:
                    continue
                n = sum(per[c][f'{m}|dl'].size * SH for c in cs)
                shn = sum(per[c][f'{m}|sh_n'].astype(float).sum() for c in cs)
                sh = sum(per[c][f'{m}|sh'].astype(float).sum() for c in cs)
                ex = sum(per[c][f'{m}|ex'].astype(float).sum() for c in cs)
                dl = sum(per[c][f'{m}|dl'].astype(float).sum() for c in cs)
                mhi = sum(per[c][f'{m}|mhi'].astype(float).sum() for c in cs)
                r = np.concatenate([per[c][f'{m}|dl'].astype(float).sum(0) / np.maximum(ref[c], 1e-12)
                                    for c in cs if c in ref])
                dd.append(dict(group=g, bb=bb, level=lev, tau=1 - (1 - lev) / 2, method=m, n_cells=len(cs),
                               loss_kwh=dl / n, shortage_freq=shn / n, mean_shortage_kwh=sh / max(shn, 1),
                               shortage_kwh_per_hh_hh=sh / n, excess_kwh=ex / n, upper_miss=mhi / n,
                               hh_ratio_p10=np.quantile(r, .1), hh_ratio_p50=np.quantile(r, .5),
                               hh_ratio_p90=np.quantile(r, .9), share_hh_worse_than_M12=float(np.mean(r > 1))))
        print(g, bb, flush=True)
pd.concat(hh).to_csv(os.path.join(out, 'hh_coverage.csv.gz'), index=False)
pd.DataFrame(tr).to_csv(os.path.join(out, 'trajectory.csv.gz'), index=False)
pd.DataFrame(dd).to_csv(os.path.join(out, 'decision_detail.csv'), index=False)
print('done')
