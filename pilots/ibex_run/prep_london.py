"""London Smart Meters (LCL) <year> (default 2013) -> data/lcl<year>.npz (Y, ids, t0), data/lcl<year>_temp.npy, data/uk_bank_holidays.csv

Same filtering as ../../prep_2013.py but WITHOUT the 800-household cap:
  all Std-tariff households with <= 1% missing half-hours in the year and non-constant load,
  gaps filled by linear interpolation. Blocks are read one at a time (bounded memory).

Usage: python prep_london.py --raw "../../../London_data/archive" --out data [--year 2012]
"""
import argparse, glob, os, shutil
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--raw', default='../../../London_data/archive')
ap.add_argument('--out', default='data')
ap.add_argument('--max-missing', type=float, default=0.01)
ap.add_argument('--year', type=int, default=2013)
a = ap.parse_args()
A = a.raw
os.makedirs(a.out, exist_ok=True)

inf = pd.read_csv(f'{A}/informations_households.csv')
std = set(inf.loc[inf.stdorToU == 'Std', 'LCLid'])
idx = pd.date_range(f'{a.year}-01-01 00:00', f'{a.year}-12-31 23:30', freq='30min')
keep_ids, rows, n_std_seen = [], [], 0
files = sorted(glob.glob(f'{A}/halfhourly_dataset/**/block_*.csv', recursive=True),
               key=lambda f: int(f.split('_')[-1][:-4]))
for f in files:
    d = pd.read_csv(f, dtype={'LCLid': str, 'tstp': str, 'energy(kWh/hh)': str})
    d.columns = ['id', 't', 'v']
    d = d[d.id.isin(std)]
    n_std_seen += d.id.nunique()
    d['t'] = pd.to_datetime(d.t.str[:19], format='%Y-%m-%d %H:%M:%S', errors='coerce')
    d['v'] = pd.to_numeric(d.v, errors='coerce').astype('float32')
    d = d[(d.t >= idx[0]) & (d.t <= idx[-1])]
    if len(d) == 0:
        continue
    W = d.pivot_table(index='t', columns='id', values='v', aggfunc='mean').reindex(idx)
    ok = W.columns[(W.isna().mean() <= a.max_missing) & (W.std() > 1e-3)]
    W = W[ok].interpolate(limit_direction='both')
    for c in ok:
        keep_ids.append(c)
        rows.append(W[c].values.astype('float32'))
    del d, W
    print(os.path.basename(f), len(keep_ids), flush=True)

np.savez_compressed(f'{a.out}/lcl{a.year}.npz', Y=np.array(rows), ids=np.array(keep_ids), t0=str(idx[0]))
w = pd.read_csv(f'{A}/weather_hourly_darksky.csv', usecols=['time', 'temperature'])
w['time'] = pd.to_datetime(w.time)
w = w.drop_duplicates('time').set_index('time').sort_index()
temp = w.temperature.reindex(w.index.union(idx)).interpolate('time').reindex(idx).values.astype('float32')
np.save(f'{a.out}/lcl{a.year}_temp.npy', temp)
shutil.copy(f'{A}/uk_bank_holidays.csv', f'{a.out}/uk_bank_holidays.csv')
print(f'done: kept {len(keep_ids)} of {n_std_seen} Std households; temp NaN = {int(np.isnan(temp).sum())}')
