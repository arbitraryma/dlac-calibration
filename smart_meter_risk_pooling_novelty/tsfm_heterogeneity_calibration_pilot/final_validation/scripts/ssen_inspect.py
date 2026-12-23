"""Data-property inspection of the SSEN pool (no forecasts): per-day missing share and device-count growth."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ssen_extract import MONTHS, T0, NDAY
out = sys.argv[1]
df = pd.concat([pd.read_parquet(os.path.join(out, f'pool_{m}.parquet')) for m in MONTHS], ignore_index=True)
df = df.drop_duplicates(['lv_feeder_unique_id', 'data_collection_log_timestamp'])
ts = pd.DatetimeIndex(df.data_collection_log_timestamp)
day = ((ts - T0) / pd.Timedelta(days=1)).astype(int)
df['day'] = np.asarray(day)
n_f = df.lv_feeder_unique_id.nunique()
cnt = df.groupby('day').size() / (n_f * 48)
bad = cnt[cnt < 0.9]
print('feeders', n_f, 'days with <90% coverage:', [(int(d), str((T0 + pd.Timedelta(days=int(d))).date()), round(v, 3)) for d, v in bad.items()])
print('days present', cnt.index.min(), cnt.index.max(), len(cnt))
g = df.groupby(['lv_feeder_unique_id', 'day']).aggregate_device_count_active.median() if False else \
    df.groupby(['lv_feeder_unique_id', 'day']).aggregated_device_count_active.median().unstack()
ratio = (g.iloc[:, -30:].median(1) / g.iloc[:, :30].median(1))
print('device growth last30/first30 quantiles', ratio.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
pm = df.total_consumption_active_import / df.aggregated_device_count_active
print('per-meter Wh quantiles', pm.quantile([.5, .9, .99, .999, .9999]).round(1).to_dict(), 'max', pm.max())
