"""Convert the Ausgrid "Solar home electricity data" half-hourly CSV into the pilot format.

Download (free, CC-BY): https://www.ausgrid.com.au/Industry/Our-Research/Data-to-share/Solar-home-electricity-data
Use e.g. "2012-2013 Solar home electricity data v2.csv" (1 Jul 2012 - 30 Jun 2013, 300 homes).
Layout: a title line, then columns Customer, Generator Capacity, Postcode, Consumption Category (GC/CL/GG),
date (dd/mm/yyyy), 0:30, 1:00, ..., 0:00, [Row Quality].
Household load = GC (+ CL controlled load where present); GG (solar generation) is ignored.

Optional temperature: a CSV with columns time,temperature (hourly or half-hourly, local time), e.g. from
Open-Meteo's historical API for Sydney (-33.87, 151.21). Without it, temperature features are zero.

Sydney temperature used in the full run (Open-Meteo archive API, temperature_2m, local time):
  https://archive-api.open-meteo.com/v1/archive?latitude=-33.87&longitude=151.21&start_date=2012-07-01&end_date=2013-06-30&hourly=temperature_2m&timezone=Australia%2FSydney
  converted to data/sydney_temp_2012_13.csv (columns time,temperature).

Usage (full run):
  python prep_ausgrid.py "../../../Ausgrid/Ausgrid_solar_home_data/Solar home 2012-2013.csv" --out data/aus2012 --temp data/sydney_temp_2012_13.csv
-> aus2012.npz (Y, ids, t0) and aus2012_temp.npy, aligned to the first full day in the file, 365 days.
"""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('csv')
ap.add_argument('--out', default='aus2012')
ap.add_argument('--temp', default=None)
ap.add_argument('--days', type=int, default=365)
a = ap.parse_args()

raw = pd.read_csv(a.csv, skiprows=1, dtype=str)
raw.columns = [c.strip() for c in raw.columns]
cat = [c for c in raw.columns if c.lower().startswith('consumption')][0]
datec = [c for c in raw.columns if c.lower() == 'date'][0]
hh_cols = [c for c in raw.columns if ':' in c][:48]
assert len(hh_cols) == 48, hh_cols
raw = raw[raw[cat].isin(['GC', 'CL'])]
vals = raw[hh_cols].apply(pd.to_numeric, errors='coerce').values
raw['date'] = pd.to_datetime(raw[datec], dayfirst=True, errors='coerce')
df = pd.DataFrame(vals, columns=range(48))
df['cust'] = raw['Customer'].values
df['date'] = raw['date'].values
day = df.groupby(['cust', 'date'])[list(range(48))].sum(min_count=1)      # GC + CL
start = day.index.get_level_values(1).min()
dates = pd.date_range(start, periods=a.days, freq='D')
custs = sorted(day.index.get_level_values(0).unique())
Y = np.full((len(custs), a.days * 48), np.nan, np.float32)
for i, c in enumerate(custs):
    d = day.loc[c].reindex(dates)
    Y[i] = d.values.ravel()
miss = np.isnan(Y).mean(1)
keep = (miss <= 0.01) & (np.nanstd(Y, 1) > 1e-3)
Y = pd.DataFrame(Y[keep].T).interpolate(limit_direction='both').values.T.astype(np.float32)
ids = np.array(custs)[keep]
np.savez_compressed(a.out + '.npz', Y=Y, ids=ids, t0=str(dates[0].date()))
idx = pd.date_range(dates[0], periods=a.days * 48, freq='30min')
if a.temp:
    w = pd.read_csv(a.temp)
    w['time'] = pd.to_datetime(w['time'])
    w = w.drop_duplicates('time').set_index('time')['temperature'].sort_index()
    temp = w.reindex(w.index.union(idx)).interpolate('time').reindex(idx).values
else:
    temp = np.full(len(idx), 11.0)          # neutral value -> temperature features are constant
np.save(a.out + '_temp.npy', temp.astype(np.float32))
print(f'{len(ids)} households kept of {len(custs)}; start {dates[0].date()}; temperature: {"yes" if a.temp else "none"}')
