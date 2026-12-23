"""N-HiTS strong-candidates pilot (smart_meter_risk_pooling_novelty/docs/strong_candidates/00_PLAN.md).

Stages, one (dataset, window, seed) at a time; same data, standardisation, 84/28/28-day protocol, day-ahead
midnight forecasts, input 336, exogenous inputs and early stopping (last 7 training days) as fit_dl.py:

  G       one N-HiTS on ALL households of the stage-1 file (like lgbm:Global)
  K<k>    one N-HiTS per cluster of the stage-1 labels lab<k> (all households of the cluster), k in 2,4,8
  Lft     per evaluation household: copy of G, fine-tuned on that household only (all weights, lr 1e-4,
          <= 300 steps, validation every 25 steps, patience 3, windows_batch_size 256)
  Lhead   same, but only the output (theta) Linear of each N-HiTS block is trained (lr 1e-3)
  merge   collect stage outputs -> <out>/<dataset>_w<k>_s<seed>.npz in the stage-1 npz layout
          (E: (N_eval, 56*48, 6), names nhits:Global,K2,K4,K8,L-ft,L-head, ids = evaluation ids)

Evaluation households: London = the 400-household pilot sample (smart_meter_risk_pooling_novelty cache ids),
Ausgrid = all households of the stage-1 file. L stages can be sharded (--shard i --nshards n) so several
processes share one GPU.

Usage: python fit_nhits.py --dataset london --window 2 --seed 0 --stage G [--smoke] [--max_steps 100] [--n_eval 50]
"""
import argparse, json, os, time, logging, warnings, glob, gc
from copy import deepcopy
import numpy as np
from common import load_config, DAY
from fit_dl import build_frame, make_models

NAMES = ['nhits:Global', 'nhits:K2', 'nhits:K4', 'nhits:K8', 'nhits:L-ft', 'nhits:L-head']
STAGE_COL = {'G': 0, 'K2': 1, 'K4': 2, 'K8': 3, 'Lft': 4, 'Lhead': 5}
L_CFG = {'Lft': dict(lr=1e-4, head=False), 'Lhead': dict(lr=1e-3, head=True)}
L_COMMON = dict(max_steps=300, val_check_steps=25, patience=3, windows_batch_size=256)


def quiet():
    warnings.filterwarnings('ignore')
    for n in ['pytorch_lightning', 'lightning.pytorch', 'lightning', 'lightning_fabric', 'neuralforecast']:
        logging.getLogger(n).setLevel(logging.ERROR)


def eval_ids(cfg, a, ids_all):
    if a.dataset == 'london':
        c = np.load(os.path.join(cfg['paths']['pilot_cache'], f'london_w{a.window}.npz'), allow_pickle=True)
        ev = np.array([str(x) for x in c['ids']])
    else:
        ev = np.array([str(x) for x in ids_all])
    assert set(ev) <= set(str(x) for x in ids_all)
    return ev[:a.n_eval] if a.n_eval else ev


try:
    import pytorch_lightning as _pl

    class StepRecorder(_pl.Callback):
        """neuralforecast drops the trainer after fit, so record the number of optimisation steps on the model
        (module-level class so the model stays picklable)."""
        def on_train_end(self, trainer, pl_module):
            pl_module._steps_done = int(trainer.global_step)
except ImportError:                                   # merge stage runs without torch
    StepRecorder = None


def add_step_recorder(m):
    cbs = m.trainer_kwargs.setdefault('callbacks', [])
    if not any(isinstance(c, StepRecorder) for c in cbs):
        cbs.append(StepRecorder())
    return m


def cv_predict(nf, df, n_ev):
    cv = nf.cross_validation(df=df, n_windows=n_ev, step_size=DAY, val_size=7 * DAY, refit=False)
    cv = cv.sort_values(['unique_id', 'ds'])
    col = [c for c in cv.columns if c not in ('unique_id', 'ds', 'cutoff', 'y')][0]
    n = cv['unique_id'].nunique()
    return cv[col].values.reshape(n, n_ev * DAY).astype(np.float32), cv['y'].values.reshape(n, -1)


def train_global(cfg, a, ids, mask_eval, max_steps):
    """Train one N-HiTS on households `ids`; return errors on the evaluation rows (mask_eval) and the model."""
    from neuralforecast import NeuralForecast
    df, futr, Z, n_ev, _ = build_frame(cfg, a.dataset, a.window, ids)
    m = add_step_recorder(make_models(cfg, ['NHITS'], futr, False, a.seed)[0])
    if max_steps:
        m.max_steps = max_steps
        m.trainer_kwargs['max_steps'] = max_steps
        if m.num_lr_decays > 0:
            m.lr_decay_steps = max(max_steps // m.num_lr_decays, 1)
    nf = NeuralForecast(models=[m], freq='30min')
    yhat, y = cv_predict(nf, df, n_ev)
    assert np.allclose(y, Z[:, -n_ev * DAY:], atol=1e-5), 'alignment check failed'
    E = (Z[:, -n_ev * DAY:] - yhat)[mask_eval]
    return E, nf.models[0], dict(steps=int(getattr(nf.models[0], '_steps_done', -1)), n_train=len(ids))


def configure_local(m, mode):
    c = {**L_COMMON, **L_CFG[mode]}
    m.learning_rate = c['lr']
    m.max_steps = c['max_steps']
    m.trainer_kwargs['max_steps'] = c['max_steps']
    m.val_check_steps = c['val_check_steps']
    m.early_stop_patience_steps = c['patience']
    assert m._early_stop_kwargs is not None, 'G was trained without early stopping'
    m._early_stop_kwargs['patience'] = c['patience']
    m.windows_batch_size = c['windows_batch_size']
    if m.num_lr_decays > 0:
        m.lr_decay_steps = max(c['max_steps'] // m.num_lr_decays, 1)
    if c['head']:
        for p in m.parameters():
            p.requires_grad = False
        for b in m.blocks:
            for p in b.layers[-1].parameters():
                p.requires_grad = True
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--window', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--stage', required=True, choices=['G', 'K2', 'K4', 'K8', 'Lft', 'Lhead', 'merge'])
    ap.add_argument('--out', default='results/candidates_nhits')
    ap.add_argument('--max_steps', type=int, default=0, help='override G/K max_steps (smoke only)')
    ap.add_argument('--n_eval', type=int, default=0, help='first n evaluation households only (smoke)')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    a = ap.parse_args()
    quiet()
    cfg = load_config(a.config)
    cfg['paths'].setdefault('pilot_cache', '../smart_meter_risk_pooling_novelty/results/cache')
    tag = f'{a.dataset}_w{a.window}_s{a.seed}' + ('_smoke' if (a.max_steps or a.n_eval) else '')
    wd = os.path.join(a.out, tag)
    os.makedirs(wd, exist_ok=True)
    st1 = np.load(os.path.join(cfg['paths']['candidates'], f'{a.dataset}_w{a.window}.npz'), allow_pickle=True)
    ids_all = np.array([str(x) for x in st1['ids']])
    ev = eval_ids(cfg, a, ids_all)
    T0 = time.time()

    if a.stage == 'merge':
        E = None
        info = dict(dataset=a.dataset, window=a.window, seed=a.seed, N_eval=len(ev), stages={})
        for st, j in STAGE_COL.items():
            fs = sorted(glob.glob(os.path.join(wd, f'{st}.npz'))) or sorted(glob.glob(os.path.join(wd, f'{st}_shard*.npz')))
            if not fs:
                print(f'  missing stage {st}', flush=True)
                continue
            parts = [np.load(f, allow_pickle=True) for f in fs]
            pid = np.concatenate([p['ids'] for p in parts]); pE = np.concatenate([p['E'] for p in parts])
            pos = {k: i for i, k in enumerate(pid)}
            assert set(pos) == set(ev), f'{st}: households do not match the evaluation set'
            if E is None:
                E = np.full((len(ev), pE.shape[1], len(NAMES)), np.nan, np.float32)
            E[:, :, j] = pE[[pos[k] for k in ev]]
            info['stages'][st] = [json.load(open(f.replace('.npz', '_info.json'))) for f in fs]
        sel = [np.where(ids_all == k)[0][0] for k in ev]
        extra = {k: st1[k][sel] for k in ['lab2', 'lab4', 'lab8', 'tvar', 'tmad', 'mean_load', 'sd_load']}
        extra.update({k: st1[k] for k in ['td', 't0', 'window', 'val_days', 'test_days']})
        out = os.path.join(a.out, f'{tag}.npz')
        np.savez(out, E=E, names=np.array(NAMES), ids=ev, seed=a.seed, smoke=bool(a.max_steps or a.n_eval), **extra)
        json.dump(info, open(out.replace('.npz', '_info.json'), 'w'), indent=1)
        print(f'saved {out}  E {E.shape}  NaN columns: {[NAMES[j] for j in range(len(NAMES)) if np.isnan(E[:, :, j]).any()]}')
        return

    import torch
    torch.set_num_threads(max(1, int(os.environ.get('NHITS_THREADS', '2'))))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    info = dict(stage=a.stage, dataset=a.dataset, window=a.window, seed=a.seed, device=dev,
                gpu=torch.cuda.get_device_name(0) if dev == 'cuda' else None, n_eval=len(ev))

    if a.stage == 'G':
        mask = np.isin(ids_all, ev)
        E, model, inf = train_global(cfg, a, ids_all, mask, a.max_steps)
        info.update(inf)
        torch.save(model, os.path.join(wd, 'G_model.pt'))
        np.savez(os.path.join(wd, 'G.npz'), E=E, ids=ids_all[mask])
    elif a.stage in ('K2', 'K4', 'K8'):
        lab = st1['lab' + a.stage[1]]
        Es, idl, info['clusters'] = [], [], []
        for c in np.unique(lab):
            ids_c = ids_all[lab == c]
            mask = np.isin(ids_c, ev)
            t = time.time()
            Ec, _, inf = train_global(cfg, a, ids_c, mask, a.max_steps)
            info['clusters'].append(dict(cluster=int(c), seconds=round(time.time() - t, 1), n_eval=int(mask.sum()), **inf))
            print(f'  {a.stage} cluster {c}: n={len(ids_c)} eval={mask.sum()} {time.time() - t:.0f}s steps={inf["steps"]}', flush=True)
            Es.append(Ec); idl.append(ids_c[mask])
        np.savez(os.path.join(wd, f'{a.stage}.npz'), E=np.concatenate(Es), ids=np.concatenate(idl))
    else:                                                          # Lft / Lhead
        from neuralforecast import NeuralForecast
        G = torch.load(os.path.join(wd, 'G_model.pt'), weights_only=False, map_location='cpu')
        mine = ev[a.shard::a.nshards]
        df, futr, Z, n_ev, _ = build_frame(cfg, a.dataset, a.window, mine)
        groups = dict(tuple(df.groupby('unique_id', sort=True)))
        E = np.zeros((len(mine), n_ev * DAY), np.float32)
        steps, secs = [], []
        for i in range(len(mine)):
            t = time.time()
            m = configure_local(deepcopy(G), a.stage)
            nf = NeuralForecast(models=[m], freq='30min')
            yhat, y = cv_predict(nf, groups[i], n_ev)
            assert np.allclose(y[0], Z[i, -n_ev * DAY:], atol=1e-5)
            E[i] = Z[i, -n_ev * DAY:] - yhat[0]
            steps.append(int(getattr(nf.models[0], '_steps_done', -1))); secs.append(time.time() - t)
            del nf, m
            gc.collect()                                   # per-household models must not accumulate (London OOM)
            if dev == 'cuda':
                torch.cuda.empty_cache()
            if i < 3 or i % 25 == 0:
                import resource
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
                print(f'  {a.stage} shard {a.shard} hh {i + 1}/{len(mine)}: {secs[-1]:.1f}s steps={steps[-1]} maxrss {rss:.1f} GB', flush=True)
        info.update(n_households=len(mine), sec_per_household=float(np.mean(secs)), steps=steps)
        a_shard = f'{a.stage}_shard{a.shard:02d}' if a.nshards > 1 else a.stage
        np.savez(os.path.join(wd, f'{a_shard}.npz'), E=E, ids=mine)
        a.stage = a_shard

    info['seconds'] = round(time.time() - T0, 1)
    if a.stage[:1] in 'GK':
        nv = cfg['windows']['val_days']
        Ez = np.load(os.path.join(wd, f'{a.stage}.npz'))['E']
        info.update(val_mse=float((Ez[:, :nv * DAY] ** 2).mean()), test_mse=float((Ez[:, nv * DAY:] ** 2).mean()))
    json.dump(info, open(os.path.join(wd, f'{a.stage}_info.json'), 'w'), indent=1)
    print(f'{tag} {a.stage}: {info["seconds"]:.0f}s', flush=True)


if __name__ == '__main__':
    main()
