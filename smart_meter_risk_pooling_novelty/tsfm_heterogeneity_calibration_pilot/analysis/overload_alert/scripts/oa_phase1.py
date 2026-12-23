"""Overload-alert analysis (POST-CONFIRMATORY, added after the frozen SSEN protocol), Phase 1: data check.

Reads only the frozen SSEN extraction (results/external/ssen_raw/: ssen2526.npz and the raw pool_<month>.parquet
files) and writes analysis/overload_alert/results/phase1_*.csv / .json. Nothing existing is modified.

  python analysis/overload_alert/scripts/oa_phase1.py      (env with pyarrow; IBEX: env_fm126)
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RAW = os.path.join(HERE, 'results', 'external', 'ssen_raw')
OUT = os.path.join(HERE, 'analysis', 'overload_alert', 'results')
os.makedirs(OUT, exist_ok=True)
T0 = pd.Timestamp('2025-11-01', tz='UTC')
TDS = {0: 119, 1: 149, 3: 209, 4: 239, 5: 269}            # first test day per SSEN window (td = 119 + 30 k)


def main():
    z = np.load(os.path.join(RAW, 'ssen2526.npz'), allow_pickle=True)
    Y, D, ids = z['Y'].astype(np.float64), z['devices'].astype(np.float64), np.array([str(x) for x in z['ids']])
    N, T = Y.shape
    rep = dict(status='POST-CONFIRMATORY (added after the frozen SSEN protocol)', N=int(N), T=int(T),
               npz_keys=list(z.files))
    # ---- 1. exact reconstruction of total energy against the raw parquet (all months, selected feeders)
    months = [f'{y}-{m:02d}' for y, m in [(2025, 11), (2025, 12)] + [(2026, k) for k in range(1, 9)]]
    df = pd.concat([pd.read_parquet(os.path.join(RAW, f'pool_{mo}.parquet')) for mo in months], ignore_index=True)
    rep['raw_columns'] = {c: str(t) for c, t in df.dtypes.items()}
    df = df[df.lv_feeder_unique_id.isin(set(ids))].drop_duplicates(['lv_feeder_unique_id',
                                                                    'data_collection_log_timestamp'])
    ts = pd.DatetimeIndex(df.data_collection_log_timestamp)
    ts = ts.tz_localize('UTC') if ts.tz is None else ts
    t = np.asarray(((ts - T0) / pd.Timedelta(minutes=30)).astype(int))
    ok = (t >= 0) & (t < T)
    pos = {f: i for i, f in enumerate(ids)}
    fi = df.lv_feeder_unique_id.map(pos).values[ok]
    Wh = np.full((N, T), np.nan); Dr = np.full((N, T), np.nan)
    Wh[fi, t[ok]] = df.total_consumption_active_import.values[ok]
    Dr[fi, t[ok]] = df.aggregated_device_count_active.values[ok]
    obs = np.isfinite(Wh) & np.isfinite(D) & (D > 0)
    rec = Y * 1000.0 * D                                    # reconstructed Wh = per-meter kWh * 1000 * count
    rel = np.abs(rec[obs] - Wh[obs]) / np.maximum(Wh[obs], 1e-9)
    rep['reconstruction'] = dict(n_observed=int(obs.sum()), share_observed=float(obs.mean()),
                                 devices_equal_raw=bool(np.array_equal(np.nan_to_num(Dr, nan=-1),
                                                                       np.nan_to_num(D, nan=-1))),
                                 max_rel_err=float(rel.max()), p99_rel_err=float(np.quantile(rel, 0.99)),
                                 max_abs_err_Wh=float(np.abs(rec[obs] - Wh[obs]).max()),
                                 n_gap_filled=int((~obs).sum()))
    # ---- 2. device-count variability
    dv = D.copy(); dv[~(dv > 0)] = np.nan
    fe = []
    for i in range(N):
        x = dv[i][np.isfinite(dv[i])]
        fe.append(dict(feeder=ids[i], dmin=x.min(), dmed=np.median(x), dmax=x.max(), ratio=x.max() / x.min(),
                       cv=x.std() / x.mean(), n_changes=int((np.diff(x) != 0).sum())))
    fe = pd.DataFrame(fe)
    fe.to_csv(os.path.join(OUT, 'phase1_device_count_by_feeder.csv'), index=False)
    rep['device_count_feeders'] = fe[['dmin', 'dmed', 'dmax', 'ratio', 'cv', 'n_changes']].describe(
        percentiles=[.05, .25, .5, .75, .95]).round(4).to_dict()
    # within-window (56-day calendar window + 84-day training history) and test-period variability
    rows = []
    D3 = dv.reshape(N, -1, 48)
    for w, td in TDS.items():
        for nm, a, b in (('test', td, td + 28), ('pretest28', td - 28, td), ('train84', td - 112, td - 28),
                         ('window56', td - 28, td + 28)):
            x = D3[:, a:b]
            mx, mn = np.nanmax(x, (1, 2)), np.nanmin(x, (1, 2))
            rows.append(dict(window=w, td=td, span=nm, days=f'{a}..{b - 1}',
                             max_over_min_median=float(np.median(mx / mn)),
                             max_over_min_p95=float(np.quantile(mx / mn, .95)),
                             max_over_min_max=float((mx / mn).max()),
                             share_feeders_constant=float((mx == mn).mean())))
    # forecast-time count: last observed count up to the end of day k-1 (forward fill across gaps)
    ff = pd.DataFrame(dv.T).ffill().values.T                 # (N, T)
    last_prev = np.full((N, T // 48), np.nan)
    last_prev[:, 1:] = ff[:, 47::48][:, :-1]                 # count at 23:30 of day k-1 (forward-filled)
    lp = np.repeat(last_prev, 48, 1)
    r = dv / lp - 1
    for w, td in TDS.items():
        x = r[:, td * 48:(td + 28) * 48]
        x = x[np.isfinite(x)]
        rows.append(dict(window=w, td=td, span='test: actual / last(k-1) - 1', days=f'{td}..{td + 27}',
                         share_exact=float((x == 0).mean()), mean_abs=float(np.abs(x).mean()),
                         p99_abs=float(np.quantile(np.abs(x), .99)), max_abs=float(np.abs(x).max()),
                         mean=float(x.mean())))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'phase1_device_count_windows.csv'), index=False)
    x = r[np.isfinite(r)]
    rep['forecast_time_count'] = dict(rule='last observed count at or before 23:30 UTC of day k-1 (forward-filled)',
                                      share_exact_all_days=float((x == 0).mean()),
                                      mean_abs_rel=float(np.abs(x).mean()),
                                      p99_abs_rel=float(np.quantile(np.abs(x), .99)), max_abs_rel=float(np.abs(x).max()))
    # ---- 3. load scale (total kW = 2 * kWh per half-hour)
    kW = 2 * Y * dv
    rep['total_kW'] = dict(median_feeder_mean=float(np.nanmedian(np.nanmean(kW, 1))),
                           median_feeder_max=float(np.nanmedian(np.nanmax(kW, 1))),
                           max=float(np.nanmax(kW)))
    json.dump(rep, open(os.path.join(OUT, 'phase1_report.json'), 'w'), indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))
    print(pd.DataFrame(rows).to_string())


if __name__ == '__main__':
    main()
