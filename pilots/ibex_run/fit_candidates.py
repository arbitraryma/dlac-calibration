"""Stage 1 (heavy): fit all candidates for one (dataset, test window) and save their forecast ERRORS.

Candidates (10): {linear, lgbm} x {Global, K2, K4, K8, Local}, fit on the 84-day training window ending
28 days before the test start. Errors (standardised scale) are saved for the 28 validation + 28 test days.

Usage: python fit_candidates.py --dataset london --window 3 [--n-jobs 16] [--smoke] [--n 50]
Output: <paths.candidates>/<dataset>_w<k>.npz
"""
import argparse, json, os, time, resource, sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from common import (load_config, load, test_days, standardise, live_mask, features, gbm_X, profile_feats,
                    cluster, gram, fit_linear, lin_errors, DAY)

CAND = [f'lin:{m}' for m in ('Global', 'K2', 'K4', 'K8', 'Local')] + \
       [f'lgbm:{m}' for m in ('Global', 'K2', 'K4', 'K8', 'Local')]


def peak_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 ** 3 if sys.platform == 'darwin' else 1024 ** 2)


def lgbm_params(cfg, kind, smoke, seed, n_jobs):
    p = dict(cfg['lgbm'][kind])
    if smoke:
        p.update(cfg['smoke'][kind])
    p.update(random_state=seed, n_jobs=n_jobs, verbose=-1, deterministic=True, force_row_wise=True,
             subsample=1.0, colsample_bytree=1.0)
    return p


def _fit_local(params, Xtr, ytr, Xev):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(**params)
    m.fit(Xtr, ytr)
    return m.predict(Xev).astype(np.float32)


def fit_lgbm(Xg, Z, tr, ev, labs, cfg, smoke, seed, n_jobs, log):
    import lightgbm as lgb
    N = len(Z)
    F = Xg.shape[2]
    n_ev = ev.stop - ev.start
    P = np.zeros((N, n_ev, 5), np.float32)
    pp = lgbm_params(cfg, 'pooled', smoke, seed, n_jobs)

    def pooled(idx):
        m = lgb.LGBMRegressor(**pp)
        m.fit(Xg[idx, tr].reshape(-1, F), Z[idx, tr].ravel().astype(np.float32))
        return m.predict(Xg[idx, ev].reshape(-1, F)).reshape(len(idx), n_ev)

    t = time.time()
    P[:, :, 0] = pooled(np.arange(N))
    log(f'  lgbm Global {time.time()-t:.0f}s')
    for j, K in enumerate((2, 4, 8)):
        t = time.time()
        for c in range(K):
            idx = np.where(labs[K] == c)[0]
            P[idx, :, j + 1] = pooled(idx)
        log(f'  lgbm K{K} {time.time()-t:.0f}s')
    pl = lgbm_params(cfg, 'local', smoke, seed, 1)
    chunk = cfg['lgbm']['local_chunk']
    t = time.time()
    with Parallel(n_jobs=n_jobs) as par:
        for s in range(0, N, chunk):
            idx = range(s, min(N, s + chunk))
            out = par(delayed(_fit_local)(pl, Xg[i, tr], Z[i, tr].astype(np.float32), Xg[i, ev]) for i in idx)
            P[s:s + len(out), :, 4] = np.stack(out)
    log(f'  lgbm Local ({N} models) {time.time()-t:.0f}s')
    return Z[:, ev, None].astype(np.float32) - P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--window', type=int, required=True)
    ap.add_argument('--n-jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count())))
    ap.add_argument('--smoke', action='store_true', help='small LightGBM settings + subset of households')
    ap.add_argument('--n', type=int, default=None, help='random subset of households (default: all; smoke: config)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    T0 = time.time()
    log = lambda s: print(f'[{time.time()-T0:7.1f}s {peak_gb():5.1f}GB] {s}', flush=True)

    ds = cfg['datasets'][a.dataset]
    W = cfg['windows']
    seed = a.window + cfg.get('seed_offset', 0)
    td = test_days(cfg)[a.window]
    Y, ids, temp, off, dow, t0 = load(ds['npz'], ds['temp'], ds['hol'])
    n = a.n if a.n is not None else (cfg['smoke']['n_households'] if a.smoke else None)
    if n is not None and n < len(Y):
        sub = np.sort(np.random.default_rng(7).choice(len(Y), n, replace=False))
        Y, ids = Y[sub], ids[sub]
    # crop to [train start - 7 days, test end] (weekly lag needs 7 days before training)
    ts, nv, nt = td * DAY, W['val_days'] * DAY, W['test_days'] * DAY
    v0 = ts - nv
    tr0 = v0 - W['train_days'] * DAY
    c0, c1 = tr0 - 7 * DAY, ts + nt
    assert c0 >= 0 and c1 <= Y.shape[1], (c0, c1, Y.shape)
    tr_abs, ev_abs = slice(tr0, v0), slice(v0, c1)
    keep = live_mask(Y, [tr_abs, slice(v0, ts), slice(ts, c1)])
    Y, ids = Y[keep], ids[keep]
    log(f'{a.dataset} window {a.window} (test day {td}, {pd.Timestamp(t0) + pd.Timedelta(days=td):%Y-%m-%d}): '
        f'N={len(Y)} ({(~keep).sum()} dropped by live mask)')
    raw_tr = Y[:, tr_abs]
    mean_load, sd_load = raw_tr.mean(1), raw_tr.std(1)
    Z = standardise(Y, tr_abs)[:, c0:c1]
    del Y
    temp, off, dow = temp[c0:c1], off[c0:c1], dow[c0:c1]
    tr, ev, te = slice(tr0 - c0, v0 - c0), slice(v0 - c0, c1 - c0), slice(ts - c0, c1 - c0)
    X = features(Z, temp, off)
    labs = cluster(profile_feats(Z, tr), seed)
    log('features + clustering done')
    E_lin = lin_errors(X, Z, fit_linear(*gram(X, Z, tr), labs), ev).astype(np.float32)
    log('linear candidates done')
    Xg = gbm_X(X, dow)
    del X
    E_gbm = fit_lgbm(Xg, Z, tr, ev, labs, cfg, a.smoke, seed, a.n_jobs, log)
    del Xg
    Zte = Z[:, te]
    tvar = Zte.var(1)
    tmad = np.abs(Zte - Zte.mean(1, keepdims=True)).mean(1)
    out = a.out or os.path.join(cfg['paths']['candidates'], f'{a.dataset}_w{a.window}.npz')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, E=np.concatenate([E_lin, E_gbm], -1), names=np.array(CAND), ids=ids,
             lab2=labs[2], lab4=labs[4], lab8=labs[8], tvar=tvar, tmad=tmad,
             mean_load=mean_load, sd_load=sd_load, td=td, t0=t0, window=a.window,
             val_days=W['val_days'], test_days=W['test_days'], smoke=a.smoke)
    info = dict(dataset=a.dataset, window=a.window, td=td, N=int(len(ids)), seconds=round(time.time() - T0, 1),
                peak_gb=round(peak_gb(), 2), n_jobs=a.n_jobs, smoke=a.smoke,
                val_mse_by_candidate={c: float((np.concatenate([E_lin, E_gbm], -1)[:, :nv, k] ** 2).mean())
                                      for k, c in enumerate(CAND)})
    json.dump(info, open(out.replace('.npz', '_info.json'), 'w'), indent=1)
    log(f'saved {out}')


if __name__ == '__main__':
    main()
