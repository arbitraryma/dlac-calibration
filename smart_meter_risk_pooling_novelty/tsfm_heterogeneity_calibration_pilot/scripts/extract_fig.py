"""Small CSVs for figures from results/raw (role cells pooled): per-bin coverage, household coverage, daily coverage.
  python scripts/extract_fig.py --role confirmatory
-> results/figdata/<role>_bins.csv, <role>_hh.csv, <role>_daily.csv"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from hcal.cell import DEV, CONF
ap = argparse.ArgumentParser(); ap.add_argument('--role', default='confirmatory'); a = ap.parse_args()
cells = [(ds, w) for ds in DEV for w in (DEV if a.role == 'dev' else CONF)[ds]]
HHM = ['M00', 'M00+B', 'M01', 'M01+B', 'M02', 'M05', 'M06', 'M07', 'M09', 'M09+B', 'M10', 'M11', 'M11+B', 'M15', 'EBq',
       'A6', 'A7']
B, H, D = [], [], []
for ds, w in cells:
    for f in glob.glob(os.path.join(HERE, 'results/raw', f'{ds}_w{w}', '*.npz')):
        bb, lev = os.path.basename(f)[:-4].rsplit('_', 1)
        z = np.load(f)
        methods = sorted({k.split('|')[0] for k in z.files if k.endswith('|mlo')})
        nb = {k.split('|')[1]: z[k].sum(0) for k in z.files if k.startswith('nbin|')}
        for m in methods:
            for ax, cnt in nb.items():
                c = z[f'{m}|b_{ax}'].sum(0)
                for i in range(len(cnt)):
                    B.append((ds, w, bb, float(lev), m, ax, i, int(c[i]), int(cnt[i])))
            mis = z[f'{m}|mlo'].astype(float) + z[f'{m}|mhi']
            if m in HHM:
                cov = 1 - mis.sum(0) / (mis.shape[0] * 48)
                lo = z[f'{m}|mlo'].sum(0) / (mis.shape[0] * 48); hi = z[f'{m}|mhi'].sum(0) / (mis.shape[0] * 48)
                wd = z[f'{m}|wd'].sum(0) / (mis.shape[0] * 48)
                for i in range(len(cov)):
                    H.append((ds, w, bb, float(lev), m, i, cov[i], lo[i], hi[i], wd[i]))
                dc = z[f'{m}|daycov']
                for j in range(len(dc)):
                    D.append((ds, w, bb, float(lev), m, j + 8, float(dc[j])))
od = os.path.join(HERE, 'results/figdata'); os.makedirs(od, exist_ok=True)
pd.DataFrame(B, columns='dataset window bb level method axis bin covered n'.split()).to_csv(
    os.path.join(od, f'{a.role}_bins.csv.gz'), index=False)
pd.DataFrame(H, columns='dataset window bb level method hh cover miss_lo miss_hi width'.split()).to_csv(
    os.path.join(od, f'{a.role}_hh.csv.gz'), index=False)
pd.DataFrame(D, columns='dataset window bb level method day cover'.split()).to_csv(
    os.path.join(od, f'{a.role}_daily.csv.gz'), index=False)
print(len(B), len(H), len(D))
