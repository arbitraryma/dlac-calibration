"""Point-forecast accuracy on test days (days 28-55) for every Interface-I backbone, from the same error arrays the
calibration uses (hcal.cell.load_cell; PatchTST added through ae_ptst_cell's loader when its forecasts exist).

nMSE / nMAE: mean over unit-windows of the test mean of e^2 / |e|, e = standardised error (training-period z-scale).
MAE_kWh: mean |e| * sd_load (kWh per unit-half-hour; SSEN: per active meter).
Output: results/point/point_accuracy_units.csv (unit-window level) and point_accuracy.csv (dataset x backbone).
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(HERE, 'applied_energy_revision', 'scripts'))
import ae_ptst_cell as AP  # noqa: E402  (sets HCAL_RESULTS and wraps load_cell)
CL = AP.CL

CELLS = [('london', w) for w in (0, 1, 3, 4, 5, 7)] + [('ausgrid', w) for w in (0, 1, 2, 4, 5, 7)] + \
        [('ssen', w) for w in (0, 1, 3, 4, 5)]
BB = ['F01', 'F02', 'F03', 'F04', 'F05', 'F06', 'F07a', 'F07m', 'F08', 'F09']
OUT = os.path.join(HERE, 'applied_energy_revision', 'results', 'point')
TEST = slice(28, 56)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for ds, w in CELLS:
        p = os.path.join(AP.CAND[ds], f'{ds}_w{w}_s0.npz')
        c = AP.load_cell(ds, w) if os.path.exists(p) else AP._orig(ds, w)
        for b in BB:
            if b not in c['err']:
                continue
            e = c['err'][b][TEST]                                   # (days, N, S, H)
            mse = np.nanmean(e ** 2, axis=(0, 2, 3)); mae = np.nanmean(np.abs(e), axis=(0, 2, 3))
            for i in range(c['N']):
                rows.append((ds, w, b, c['ids'][i], mse[i], mae[i], mae[i] * c['sd_load'][i], c['mean_load'][i]))
        print('done', ds, w, sorted(c['err']), flush=True)
    u = pd.DataFrame(rows, columns=['ds', 'w', 'bb', 'unit', 'nMSE', 'nMAE', 'MAE_kWh', 'mean_load'])
    u.to_csv(os.path.join(OUT, 'point_accuracy_units.csv.gz'), index=False)
    s = u.groupby(['ds', 'bb']).agg(n_unit_windows=('unit', 'size'), nMSE=('nMSE', 'mean'), nMAE=('nMAE', 'mean'),
                                     MAE_kWh=('MAE_kWh', 'mean'), nMSE_median=('nMSE', 'median')).reset_index()
    s.to_csv(os.path.join(OUT, 'point_accuracy.csv'), index=False)
    print(s.to_string())


if __name__ == '__main__':
    main()
