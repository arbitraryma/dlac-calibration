"""Test-day point accuracy per backbone and cell (nMSE = MSE / test variance of the standardised load; MAE).
-> results/tables/point_accuracy.csv"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from hcal import cell as CL
rows = []
for ds in CL.DEV:
    for w in sorted(CL.DEV[ds] + CL.CONF[ds]):
        c = CL.load_cell(ds, w)
        tv = np.nanvar(c['Y'][28:], axis=(0, 2, 3))
        for bb, e in c['err'].items():
            et = e[28:]
            rows.append(dict(dataset=ds, window=w, role='dev' if w in CL.DEV[ds] else 'confirmatory', bb=bb,
                             nmse=float(np.mean(np.nanmean(et ** 2, axis=(0, 2, 3)) / tv)),
                             mse=float(np.nanmean(et ** 2)), mae=float(np.nanmean(np.abs(et)))))
        print(ds, w, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(HERE, 'results/tables/point_accuracy.csv'), index=False)
