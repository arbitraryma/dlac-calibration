"""External validation data: SSEN LV-feeder half-hourly smart-meter consumption (Weave GeoParquet mirror).

Source: public bucket s3://weave.energy/smart-meter/<YYYY-MM>.parquet (eu-west-2, anonymous), built by the Weave
pipeline (github.com/centre-for-ai-and-climate/weave, MIT code) from DNO open data; only dno_alias == 'SSEN' rows are
used (SSEN Distribution "Smart Meter LV Feeder Usage", Rights: Creative Commons Attribution 4.0).
Period: 2025-11-01 00:00 UTC .. 2026-08-31 23:30 UTC (304 days), i.e. strictly after the public releases of
Chronos-2 (arXiv 2510.15821, Oct 2025) and TimesFM-2.5 (Sept 2025).

Selection (fixed in EXTERNAL_VALIDATION_PROTOCOL.md before any forecasting; uses no forecast or test outcome):
  pass 1 (2025-11 file): feeders with >= 95 % of half-hours present and median active device count >= 10
  -> random candidate pool of POOL feeders (seed 20261210)
  pass 2 (all months, pool only): after de-duplication (first row per feeder x timestamp), eligible if
    * missing half-hours <= 0.5 % of the 304 x 48 grid and no gap longer than 4 half-hours,
    * active device count min >= 10 and max / min <= 1.25 over the period,
    * 0 <= consumption < 20,000 Wh everywhere (the Weave outlier bound), and no 2-day run of zeros,
  -> N_FINAL eligible feeders sampled at random (seed 20261210). Remaining gaps (<= 4 half-hours) are filled by the
     feeder's value at the same half-hour 7 days earlier (a forecast-time-available value; documented).
Target: total active import in kWh per half-hour (Wh / 1000).

  python ssen_extract.py --stage download|build --out <dir>
"""
import argparse, json, os, time
import numpy as np
import pandas as pd

MONTHS = [f'{y}-{m:02d}' for y, m in [(2025, 11), (2025, 12)] + [(2026, k) for k in range(1, 9)]]
T0, NDAY = pd.Timestamp('2025-11-01', tz='UTC'), 304
POOL, N_FINAL, SEED = 900, 300, 20261210
COLS = ['dno_alias', 'lv_feeder_unique_id', 'data_collection_log_timestamp', 'total_consumption_active_import',
        'aggregated_device_count_active']


def fs():
    import pyarrow.fs as f
    return f.S3FileSystem(anonymous=True, region='eu-west-2')


def read_month(month, feeders=None):
    import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
    pf = pq.ParquetFile(f'weave.energy/smart-meter/{month}.parquet', filesystem=fs())
    out = []
    fset = None if feeders is None else pa.array(sorted(feeders))
    for b in pf.iter_batches(columns=COLS, batch_size=2_000_000):
        m = pc.equal(b.column('dno_alias'), 'SSEN')
        if fset is not None:
            m = pc.and_(m, pc.is_in(b.column('lv_feeder_unique_id'), value_set=fset))
        b = b.filter(m)
        if b.num_rows:
            out.append(b.drop_columns(['dno_alias']).to_pandas())
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=COLS[1:])


def download(a):
    os.makedirs(a.out, exist_ok=True)
    t = time.time()
    p1 = os.path.join(a.out, 'pass1_2025-11.parquet')
    if not os.path.exists(p1):
        df = read_month('2025-11')
        df.to_parquet(p1)
    df = pd.read_parquet(p1)
    df = df.drop_duplicates(['lv_feeder_unique_id', 'data_collection_log_timestamp'])
    n_hh = 30 * 48
    g = df.groupby('lv_feeder_unique_id').agg(n=('data_collection_log_timestamp', 'size'),
                                             dev=('aggregated_device_count_active', 'median'))
    cand = g[(g.n >= 0.95 * n_hh) & (g.dev >= 10)].index.values
    rng = np.random.default_rng(SEED)
    pool = np.sort(rng.choice(np.sort(cand), min(POOL, len(cand)), replace=False))
    info = dict(pass1_ssen_feeders=int(g.shape[0]), pass1_candidates=int(len(cand)), pool=int(len(pool)),
                pass1_rows=int(len(df)))
    print(info, flush=True)
    json.dump(dict(info, pool_ids=[str(x) for x in pool]), open(os.path.join(a.out, 'pool.json'), 'w'))
    for mo in MONTHS:
        f = os.path.join(a.out, f'pool_{mo}.parquet')
        if os.path.exists(f):
            continue
        d = read_month(mo, set(pool))
        d.to_parquet(f)
        print(mo, len(d), f'{time.time() - t:.0f}s', flush=True)


def build(a):
    pool = json.load(open(os.path.join(a.out, 'pool.json')))
    df = pd.concat([pd.read_parquet(os.path.join(a.out, f'pool_{mo}.parquet')) for mo in MONTHS], ignore_index=True)
    n_raw = len(df)
    df = df.drop_duplicates(['lv_feeder_unique_id', 'data_collection_log_timestamp'], keep='first')
    ts = pd.DatetimeIndex(df.data_collection_log_timestamp)
    if ts.tz is None:
        ts = ts.tz_localize('UTC')
    idx = ((ts - T0) / pd.Timedelta(minutes=30)).astype(int)
    T = NDAY * 48
    ok = (idx >= 0) & (idx < T)
    df = df[ok]; idx = np.asarray(idx[ok])
    feeders = np.array(sorted(df.lv_feeder_unique_id.unique()))
    fpos = {f: i for i, f in enumerate(feeders)}
    fi = df.lv_feeder_unique_id.map(fpos).values
    Y = np.full((len(feeders), T), np.nan); D = np.full((len(feeders), T), np.nan)
    Y[fi, idx] = df.total_consumption_active_import.values
    D[fi, idx] = df.aggregated_device_count_active.values
    # Amendment A1 (data properties only, before any forecast): evaluation span days 0..297; system-wide outage days
    # (< 10 % of the pool present) are excluded from the eligibility counts and filled like other gaps.
    T_use = 298 * 48
    pres = np.isfinite(Y[:, :T_use]).reshape(len(feeders), 298, 48).mean((0, 2))
    outage = np.flatnonzero(pres < 0.10)
    keep_t = np.ones(T_use, bool)
    for dd in outage:
        keep_t[dd * 48:(dd + 1) * 48] = False
    Y = Y[:, :T_use]; D = D[:, :T_use]
    PM = Y / np.where(D > 0, D, np.nan)                            # Wh per active meter
    rows = []
    for i, f in enumerate(feeders):
        y, d = PM[i][keep_t], D[i][keep_t]
        miss = np.isnan(y)
        runs, r = 0, 0
        for m in miss:
            r = r + 1 if m else 0
            runs = max(runs, r)
        z, zr = (y == 0), 0
        zmax = 0
        for v in z:
            zr = zr + 1 if v else 0
            zmax = max(zmax, zr)
        dv = d[np.isfinite(d)]
        rows.append(dict(feeder=f, miss=float(miss.mean()), maxgap=int(runs),
                         dev_min=float(dv.min()) if len(dv) else 0, dev_max=float(dv.max()) if len(dv) else 0,
                         ymax=float(np.nanmax(y)) if (~miss).any() else np.nan,
                         ymin=float(np.nanmin(y)) if (~miss).any() else np.nan, zero_run=int(zmax)))
    E = pd.DataFrame(rows)
    E['eligible'] = ((E.miss <= 0.01) & (E.maxgap <= 12) & (E.dev_min >= 10)
                     & (E.ymin >= 0) & (E.ymax <= 10000) & (E.zero_run < 96))     # per-meter Wh <= 10 kWh / half-hour
    E.to_csv(os.path.join(a.out, 'eligibility.csv'), index=False)
    el = E.feeder[E.eligible].values
    rng = np.random.default_rng(SEED)
    sel = np.sort(rng.choice(np.sort(el), min(N_FINAL, len(el)), replace=False))
    si = np.array([fpos[f] for f in sel])
    Ys = PM[si] / 1000.0                                          # kWh per meter per half-hour
    filled = 0
    for i in range(len(sel)):                                     # gap fill: same half-hour 7 days earlier
        for t in np.flatnonzero(np.isnan(Ys[i])):
            src = t - 7 * 48
            while src >= 0 and np.isnan(Ys[i, src]):
                src -= 7 * 48
            Ys[i, t] = Ys[i, src] if src >= 0 else np.nanmean(Ys[i, t % 48::48][:7])
            filled += 1
    assert np.isfinite(Ys).all()
    out = os.path.join(a.out, 'ssen2526')
    np.savez_compressed(out + '.npz', Y=Ys.astype(np.float32), ids=sel, t0='2025-11-01',
                        devices=D[si].astype(np.float32), outage_days=outage)
    T = T_use
    np.save(out + '_temp.npy', np.zeros(T, np.float32))           # no temperature (forecast-time information only)
    info = dict(outage_days=[int(x) for x in outage],
                outage_dates=[str((T0 + pd.Timedelta(days=int(x))).date()) for x in outage], n_raw_rows=int(n_raw), n_rows_dedup=int(len(df)), pool=len(pool['pool_ids']),
                pool_with_data=int(len(feeders)), eligible=int(len(el)), selected=int(len(sel)), filled=int(filled),
                filled_share=filled / Ys.size, T=T, t0=str(T0), units='kWh per active meter per half-hour (UTC days)',
                pass1=dict((k, v) for k, v in pool.items() if k != 'pool_ids'))
    json.dump(info, open(out + '_info.json', 'w'), indent=1)
    print(info)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['download', 'build'])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    {'download': download, 'build': build}[a.stage](a)
