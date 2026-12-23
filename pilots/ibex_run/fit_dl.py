"""Stage 1b (GPU): deep-learning global candidates (N-HiTS, PatchTST via neuralforecast) for one (dataset, window).

Same households (ids from the stage-1 file), same standardisation (training-window mean/sd per household), same
84 training days; early stopping on the last 7 training days only. Day-ahead: horizon 48 issued at midnight,
input window 336 half-hours; forecasts for the 28 validation + 28 test days come from one trained model per
(dataset, window), issued every midnight with the observed history up to the end of the previous day.
Exogenous (future-known) inputs: temperature (if the dataset has it, see config dl.use_temperature),
weekend/holiday flag, half-hour of day, day of week. PatchTST in neuralforecast takes no exogenous inputs.

Usage: python fit_dl.py --dataset london --window 3 [--smoke] [--models NHITS PatchTST]
Output: <paths.candidates_dl>/<dataset>_w<k>.npz  (E: (N, 56*48, n_models) float32, names, ids)
"""
import argparse, json, os, time, logging
import numpy as np
import pandas as pd
from common import load_config, load, test_days, standardise, DAY


def build_frame(cfg, dataset, window, ids):
    ds = cfg['datasets'][dataset]
    W = cfg['windows']
    td = test_days(cfg)[window]
    Y, ids_all, temp, off, dow, t0 = load(ds['npz'], ds['temp'], ds['hol'])
    pos = {str(k): i for i, k in enumerate(ids_all)}
    Y = Y[[pos[str(k)] for k in ids]]
    ts, nv, nt = td * DAY, W['val_days'] * DAY, W['test_days'] * DAY
    v0 = ts - nv
    tr0 = v0 - W['train_days'] * DAY
    c0, c1 = tr0 - 7 * DAY, ts + nt
    Z = standardise(Y, slice(tr0, v0))[:, c0:c1].astype(np.float32)
    N, T = Z.shape
    stamps = pd.date_range(pd.Timestamp(t0) + pd.Timedelta(minutes=30 * c0), periods=T, freq='30min')
    ex = pd.DataFrame({'ds': stamps, 'off': off[c0:c1].astype(np.float32),
                       'hh': ((np.arange(c0, c1) % DAY) / DAY).astype(np.float32),
                       'dow': (dow[c0:c1] / 6.0).astype(np.float32)})
    futr = ['off', 'hh', 'dow']
    if cfg['dl'].get('use_temperature', {}).get(dataset, True):
        ex['temp'] = ((temp[c0:c1] - 11.0) / 6.0).astype(np.float32)          # same scaling as the linear features
        futr.append('temp')
    df = pd.DataFrame({'unique_id': np.repeat(np.arange(N), T), 'ds': np.tile(stamps, N), 'y': Z.ravel()})
    df = df.merge(ex, on='ds', how='left')
    n_ev = (c1 - v0) // DAY                     # validation + test days to forecast
    return df, futr, Z, n_ev, td


def make_models(cfg, names, futr, smoke, seed):
    from neuralforecast.models import NHITS, PatchTST
    p = cfg['dl']
    common = dict(h=DAY, input_size=7 * DAY, scaler_type='identity', random_seed=seed,
                  early_stop_patience_steps=p['patience'], val_check_steps=p['val_check_steps'],
                  max_steps=p['smoke_max_steps'] if smoke else p['max_steps'], batch_size=p['batch_size'],
                  windows_batch_size=p['windows_batch_size'], learning_rate=p['learning_rate'],
                  enable_progress_bar=False, logger=False, enable_checkpointing=False)
    out = []
    for nm in names:
        if nm == 'NHITS':
            out.append(NHITS(futr_exog_list=futr, **common, **p.get('nhits', {})))
        elif nm == 'PatchTST':
            out.append(PatchTST(**common, **p.get('patchtst', {})))
        else:
            raise ValueError(nm)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--window', type=int, required=True)
    ap.add_argument('--models', nargs='+', default=['NHITS', 'PatchTST'])
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    logging.getLogger('pytorch_lightning').setLevel(logging.WARNING)
    logging.getLogger('lightning.pytorch').setLevel(logging.WARNING)
    cfg = load_config(a.config)
    from neuralforecast import NeuralForecast
    import torch
    T0 = time.time()
    seed = a.window + cfg.get('seed_offset', 0)
    st1 = np.load(os.path.join(cfg['paths']['candidates'], f'{a.dataset}_w{a.window}.npz'), allow_pickle=True)
    ids = st1['ids']
    df, futr, Z, n_ev, td = build_frame(cfg, a.dataset, a.window, ids)
    N = len(ids)
    dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'{a.dataset} w{a.window}: N={N}, rows={len(df)}, exog={futr}, device={dev}', flush=True)
    E = np.zeros((N, n_ev * DAY, len(a.models)), np.float32)
    info = dict(dataset=a.dataset, window=a.window, N=N, exog=futr, device=dev, smoke=a.smoke, models={})
    for j, nm in enumerate(a.models):
        t0 = time.time()
        nf = NeuralForecast(models=make_models(cfg, [nm], futr, a.smoke, seed), freq='30min')
        # one model trained on data before the first cutoff (= the 84 training days, preceded by 7 days of input);
        # early stopping on the last 7 of those days; then 56 midnight forecasts without refitting
        cv = nf.cross_validation(df=df, n_windows=n_ev, step_size=DAY, val_size=7 * DAY, refit=False)
        cv = cv.sort_values(['unique_id', 'ds'])
        yhat = cv[nm].values.reshape(N, n_ev * DAY).astype(np.float32)
        E[:, :, j] = Z[:, -n_ev * DAY:] - yhat
        assert np.allclose(cv['y'].values.reshape(N, -1), Z[:, -n_ev * DAY:], atol=1e-5), 'alignment check failed'
        secs = time.time() - t0
        nv = cfg['windows']['val_days']
        info['models'][nm] = dict(seconds=round(secs, 1), val_mse=float((E[:, :nv * DAY, j] ** 2).mean()),
                                  test_mse=float((E[:, nv * DAY:, j] ** 2).mean()))
        print(f'  {nm}: {secs:.0f}s  val MSE {info["models"][nm]["val_mse"]:.4f}  test MSE {info["models"][nm]["test_mse"]:.4f}',
              flush=True)
    out = os.path.join(cfg['paths']['candidates_dl'], f'{a.dataset}_w{a.window}.npz')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, E=E, names=np.array([f'dl:{m}' for m in a.models]), ids=ids, smoke=a.smoke)
    info['seconds'] = round(time.time() - T0, 1)
    json.dump(info, open(out.replace('.npz', '_info.json'), 'w'), indent=1)
    print(f'saved {out} ({info["seconds"]:.0f}s)')


if __name__ == '__main__':
    main()
