"""C2 (review 2): seasonal-naive benchmark for Table 3. Forecast = same half-hour one week earlier (y_{k-7,t}).
Same cells, test days (28-55), training-standardised scale and aggregation as scripts/ae_point.py: nMSE = mean over
unit-windows of the test mean of e^2; MAE_kWh = mean |e| * sd_load. Uses only the stored standardised truth Y.
Run from tsfm_heterogeneity_calibration_pilot/: python applied_energy_revision/revision_notes/partC/scripts/c2_seasonal_naive.py
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.getcwd())
from hcal import cell as CL  # noqa: E402

CELLS = [('london', w) for w in (0, 1, 3, 4, 5, 7)] + [('ausgrid', w) for w in (0, 1, 2, 4, 5, 7)] + \
        [('ssen', w) for w in (0, 1, 3, 4, 5)]
TEST = slice(28, 56)
OUT = 'applied_energy_revision/revision_notes/partC'
rows = []
for ds, w in CELLS:
    c = CL.load_cell(ds, w)
    Y = c['Y']                                       # (ND, N, S, H) standardised
    e = Y[TEST] - Y[21:49]                           # one week earlier, same slot and half-hour
    # sanity: a stored backbone error reproduces ae_point's definition
    mse = np.nanmean(e ** 2, axis=(0, 2, 3)); mae = np.nanmean(np.abs(e), axis=(0, 2, 3))
    for i in range(c['N']):
        rows.append((ds, w, 'SN7', c['ids'][i], mse[i], mae[i], mae[i] * c['sd_load'][i]))
    print('done', ds, w, c['N'], flush=True)
u = pd.DataFrame(rows, columns=['ds', 'w', 'bb', 'unit', 'nMSE', 'nMAE', 'MAE_kWh'])
s = u.groupby(['ds', 'bb']).agg(n_unit_windows=('unit', 'size'), nMSE=('nMSE', 'mean'), nMAE=('nMAE', 'mean'),
                                 MAE_kWh=('MAE_kWh', 'mean'), nMSE_median=('nMSE', 'median')).reset_index()
s.to_csv(os.path.join(OUT, 'C2_seasonal_naive.csv'), index=False)
print(s.to_string())
