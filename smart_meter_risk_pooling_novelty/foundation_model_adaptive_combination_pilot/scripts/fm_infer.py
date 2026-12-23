"""Zero-shot FM inference (pretrained weights only, no parameter updates) for one (model, dataset, window, household
set). EXPERIMENTAL_DESIGN.md §2-4.

For each evaluation household and each of the 56 validation + test origins (midnight of day v0 + j), the context is
the `ctx_days` x 48 half-hours of raw kWh load strictly before the origin; the forecast covers the 48 half-hours of
day j. Univariate, households independent (no cross-series attention: Chronos-2 gets one group per series).
Outputs are mapped to the training-window standardised scale (common.standardise) and stored with the realised Z.

  python scripts/fm_infer.py --model chronos2 --dataset london --window 2 --hh pilot [--smoke]
Resumable: household chunks are checkpointed in results/fm_raw/parts/<tag>/ and skipped when present.
-> results/fm_raw/<model>_<dataset>_w<k>_<hh>[_ctx<d>].npz
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IBEX_RUN = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'ibex_run')
sys.path.insert(0, IBEX_RUN)
from common import load_config, load, test_days, live_mask, DAY  # noqa: E402

CKPT = os.environ.get('FM_CKPT', '/ibex/user/USER/ra_ms_sap/fm_ckpt')
REV = {'chronos2': ('amazon/chronos-2', '29ec3766d36d6f73f0696f85560a422f50e8498c'),
       'timesfm25': ('google/timesfm-2.5-200m-pytorch', '1d952420fba87f3c6dee4f240de0f1a0fbc790e3')}
CH_Q = [0.01] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.99]          # Chronos-2 native levels (21)
TF_Q = [round(0.1 * i, 1) for i in range(1, 10)]                              # TimesFM 2.5 native deciles
ND = 56


def local_path(model):
    repo, rev = REV[model]
    return os.path.join(CKPT, repo.replace('/', '--'), rev)


class Chronos2:
    levels = CH_Q
    point_name = 'median'          # set from the API check in load(); never called a mean unless it is one

    def __init__(self, device, batch):
        import torch
        from chronos import Chronos2Pipeline
        self.torch = torch
        self.pipe = Chronos2Pipeline.from_pretrained(local_path('chronos2'), device_map=device, dtype=torch.float32)
        assert [round(q, 4) for q in self.pipe.quantiles] == [round(q, 4) for q in CH_Q], self.pipe.quantiles
        self.levels = list(self.pipe.quantiles)          # native training levels: no interpolation
        self.batch = batch

    def predict(self, X):
        """X (B, C) float -> point (B, 48), quantiles (B, 48, Q)."""
        P, Qs = [], []
        for s in range(0, len(X), self.batch):
            xb = [self.torch.tensor(x[None], dtype=self.torch.float32) for x in X[s:s + self.batch]]   # (1, C) each
            q, m = self.pipe.predict_quantiles(xb, prediction_length=DAY, quantile_levels=self.levels,
                                               batch_size=self.batch, cross_learning=False)
            Qs.append(np.stack([qq[0].cpu().numpy() for qq in q]))            # (b, 48, Q)
            P.append(np.stack([mm[0].cpu().numpy() for mm in m]))             # (b, 48): the API's "mean" = median
        P, Qs = np.concatenate(P), np.concatenate(Qs)
        return P, Qs, P.copy()


class TimesFM25:
    levels = TF_Q
    point_name = 'mean'

    def __init__(self, device, batch, max_context):
        import torch, timesfm
        torch.set_float32_matmul_precision('high')
        self.m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(local_path('timesfm25'), torch_compile=False)
        self.m.compile(timesfm.ForecastConfig(max_context=max_context, max_horizon=256, normalize_inputs=True,
                                              use_continuous_quantile_head=True, force_flip_invariance=True,
                                              infer_is_positive=True, fix_quantile_crossing=True,
                                              per_core_batch_size=batch))
        self.batch = batch

    def predict(self, X):
        P, Qs, M = [], [], []
        for s in range(0, len(X), self.batch * 4):
            pt, qf = self.m.forecast(horizon=DAY, inputs=[x for x in X[s:s + self.batch * 4]])
            pt, qf = np.asarray(pt), np.asarray(qf)
            # timesfm_2p5_torch: returns (full[..., 5], full); channel 0 = mean head, channels 1..9 = quantiles
            # 0.1..0.9 (decode_index 5 = median). Primary point for MSE = the mean head; the API point (median) is kept.
            assert np.allclose(pt, qf[..., 5])
            P.append(qf[..., 0]); Qs.append(qf[..., 1:10]); M.append(pt)
        return np.concatenate(P), np.concatenate(Qs), np.concatenate(M)


def window_data(ds, w, hh):
    cfg = load_config(os.path.join(IBEX_RUN, 'config.yaml'))
    dc = cfg['datasets'][ds]
    cwd = os.getcwd(); os.chdir(IBEX_RUN)
    try:
        Y, ids, temp, off, dow, t0 = load(dc['npz'], dc['temp'], dc['hol'])
    finally:
        os.chdir(cwd)
    ids = np.array([str(x) for x in ids])
    W = cfg['windows']
    td = test_days(cfg)[w]
    ts = td * DAY
    v0 = ts - W['val_days'] * DAY
    tr0 = v0 - W['train_days'] * DAY
    c1 = ts + W['test_days'] * DAY
    keep = live_mask(Y, [slice(tr0, v0), slice(v0, ts), slice(ts, c1)])
    Y, ids = Y[keep].astype(np.float64), ids[keep]
    if hh == 'all':
        sel = ids
    elif ds == 'london':
        sel = pd.read_csv(os.path.join(HERE, 'results/selected_households_london.csv')).id.astype(str).values
    else:
        sel = pd.read_csv(os.path.join(HERE, f'results/selected_households_ausgrid_w{w}.csv')).id.astype(str).values
    pos = {k: i for i, k in enumerate(ids)}
    rows = np.array([pos[k] for k in sel])
    Y = Y[rows]
    m = Y[:, tr0:v0].mean(1)
    sd = Y[:, tr0:v0].std(1) + 1e-6                      # = common.standardise
    return dict(Y=Y, ids=sel, m=m, sd=sd, v0=v0, tr0=tr0, td=td, t0=t0, off=off, dow=dow)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(REV), required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--window', type=int, required=True)
    ap.add_argument('--hh', default='pilot', choices=['pilot', 'all'])
    ap.add_argument('--ctx-days', type=int, default=84)
    ap.add_argument('--smoke', action='store_true', help='10 households, origins 0..6')
    ap.add_argument('--chunk', type=int, default=50, help='households per checkpoint part')
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    import torch
    torch.manual_seed(0); np.random.seed(0)
    T0 = time.time()
    log = lambda s: print(f'[{time.time() - T0:7.1f}s] {s}', flush=True)
    d = window_data(a.dataset, a.window, a.hh)
    Y, N = d['Y'], len(d['Y'])
    origins = list(range(ND))
    if a.smoke:
        Y, N, origins = Y[:10], 10, list(range(7))
        for k in ('ids', 'm', 'sd'):
            d[k] = d[k][:10]
    C = a.ctx_days * DAY
    assert d['v0'] - C >= 0
    tag = f'{a.model}_{a.dataset}_w{a.window}_{a.hh}' + ('' if a.ctx_days == 84 else f'_ctx{a.ctx_days}') + \
          ('_smoke' if a.smoke else '')
    pdir = os.path.join(HERE, 'results/fm_raw/parts', tag)
    os.makedirs(pdir, exist_ok=True)
    log(f'{tag}: N={N}, origins={len(origins)}, context={C} half-hours')
    model = None
    t_inf, n_series = 0.0, 0
    for c0 in range(0, N, a.chunk):
        pf = os.path.join(pdir, f'part_{c0:05d}.npz')
        if os.path.exists(pf):
            continue
        if model is None:
            tl = time.time()
            model = Chronos2(a.device, a.batch) if a.model == 'chronos2' else TimesFM25(a.device, a.batch, 4096)
            log(f'model loaded in {time.time() - tl:.1f}s')
        idx = np.arange(c0, min(N, c0 + a.chunk))
        X = np.stack([Y[i, d['v0'] + j * DAY - C: d['v0'] + j * DAY] for i in idx for j in origins])
        assert np.isfinite(X).all()
        torch.cuda.synchronize(); ti = time.time()
        P, Q, Palt = model.predict(X)
        torch.cuda.synchronize(); t_inf += time.time() - ti; n_series += len(X)
        np.savez(pf, P=P.reshape(len(idx), len(origins), DAY).astype(np.float32),
                 Q=Q.reshape(len(idx), len(origins), DAY, -1).astype(np.float32),
                 Palt=Palt.reshape(len(idx), len(origins), DAY).astype(np.float32), idx=idx,
                 seconds=time.time() - ti)
        log(f'  part {c0}: {len(X)} series in {time.time() - ti:.1f}s, peak GPU '
            f'{torch.cuda.max_memory_allocated() / 2**30:.2f} GB')
    parts = sorted(f for f in os.listdir(pdir) if f.startswith('part_'))
    P = np.concatenate([np.load(os.path.join(pdir, f))['P'] for f in parts])
    Q = np.concatenate([np.load(os.path.join(pdir, f))['Q'] for f in parts])
    Palt = np.concatenate([np.load(os.path.join(pdir, f))['Palt'] for f in parts])
    secs = float(sum(np.load(os.path.join(pdir, f))['seconds'] for f in parts))
    assert len(P) == N, (len(P), N)
    # realised target on the same days, standardised scale; FM outputs mapped with the training mean / sd
    Yev = np.stack([Y[:, d['v0'] + j * DAY: d['v0'] + (j + 1) * DAY] for j in origins], 1)       # (N, nO, 48) kWh
    sc = lambda x: (x - d['m'][:, None, None]) / d['sd'][:, None, None]
    Z = sc(Yev)
    Zp = sc(P.astype(np.float64))
    Zalt = sc(Palt.astype(np.float64))
    Zq = (Q.astype(np.float64) - d['m'][:, None, None, None]) / d['sd'][:, None, None, None]
    levels = (Chronos2 if a.model == 'chronos2' else TimesFM25).levels
    cross = float((np.diff(Q, axis=-1) < -1e-6).mean())
    out = os.path.join(HERE, 'results/fm_raw', tag + '.npz')
    np.savez(out, E=(Z - Zp).reshape(N, -1).astype(np.float32), Zq=Zq.astype(np.float32), Z=Z.astype(np.float32),
             E_alt=(Z - Zalt).reshape(N, -1).astype(np.float32), P_kwh=P, Palt_kwh=Palt, Q_kwh=Q, ids=d['ids'],
             levels=np.array(model.levels if model is not None else levels), mean_load=d['m'], sd_load=d['sd'] - 1e-6,
             origins=np.array(origins), td=d['td'], window=a.window, dataset=a.dataset, model=a.model,
             point_name=('median (API mean = median)' if a.model == 'chronos2' else 'mean head (channel 0)'),
             alt_name=('median' if a.model == 'chronos2' else 'median (API point, channel 5)'), ctx=C)
    info = dict(tag=tag, model=a.model, checkpoint=REV[a.model], N=int(N), origins=len(origins), context=C,
                series=int(N * len(origins)), inference_seconds_this_run=round(t_inf, 1),
                inference_seconds_all_parts=round(secs, 1), series_this_run=n_series,
                peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                quantile_crossing_share=cross, nonfinite=int((~np.isfinite(Q)).sum() + (~np.isfinite(P)).sum()),
                negative_point_share=float((P < 0).mean()), torch=torch.__version__,
                wall_seconds=round(time.time() - T0, 1))
    json.dump(info, open(out.replace('.npz', '_info.json'), 'w'), indent=1)
    log(json.dumps(info))


if __name__ == '__main__':
    main()
