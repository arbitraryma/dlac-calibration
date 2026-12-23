"""Test-day point accuracy per backbone on the SSEN external cells (same definitions as scripts/point_accuracy.py:
nMSE = per-household MSE / per-household test variance, averaged; MSE and MAE in standardised units; MAE_kWh in kWh
per meter per half-hour when the cell carries a scale). Descriptive only. -> results/tables/fv_point_ext.csv"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
from hcal import cell as CL
rows = []
for w in CL.EXT['ssen']:
    c = CL.load_cell('ssen', w)
    tv = np.nanvar(c['Y'][28:], axis=(0, 2, 3))
    for bb, e in c['err'].items():
        et = e[28:]
        rows.append(dict(dataset='ssen', window=w, role='external', bb=bb,
                         nmse=float(np.mean(np.nanmean(et ** 2, axis=(0, 2, 3)) / tv)),
                         mse=float(np.nanmean(et ** 2)), mae=float(np.nanmean(np.abs(et)))))
    print('ssen', w, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(HERE, 'results/tables/fv_point_ext.csv'), index=False)
