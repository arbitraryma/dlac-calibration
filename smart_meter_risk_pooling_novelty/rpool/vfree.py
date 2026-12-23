"""V-independent methods for one (dataset, window): singles, EW, Qin-static (M1), FGC-static (M6 static),
EWA per household / per slot (M7), and the original-protocol SAP/RA-CV/Slot-SAP/SlotRA-CV/AdaptV (M2/M3/M12-O/M13-O).
Output format per method: sse_d / sae_d (N, 42) daily sums for days 14..55, sse_s / sae_s (N, S) over test days."""
import os, time
import numpy as np
from .core import Cum, DAY, norm_Q, simplex_qp
from .experiment import NV, NT, TUNE0, FGC_GRID, fgc_weights
from .orig import run_original, adaptive_v

ETAS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]


def _pack(out, name, e_days, S):
    """e_days: (N, nJ, 48) combined errors for days 14..55."""
    N, nJ, _ = e_days.shape
    er = e_days.reshape(N, nJ, S, DAY // S)
    out[f'{name}|sse_d'] = (er ** 2).sum((2, 3))
    out[f'{name}|sae_d'] = np.abs(er).sum((2, 3))
    out[f'{name}|sse_s'] = (er[:, NV - TUNE0:] ** 2).sum((1, 3))
    out[f'{name}|sae_s'] = np.abs(er[:, NV - TUNE0:]).sum((1, 3))
    out[f'{name}|bias'] = er[:, NV - TUNE0:].mean((1, 2, 3))
    out[f'{name}|sse_full'] = (er ** 2).sum(3).astype(np.float32)
    out[f'{name}|sae_full'] = np.abs(er).sum(3).astype(np.float32)


def static_err(E, W):
    """W (N, M) or (N, S, M) static -> (N, nJ, 48) combined errors for days 14..55."""
    S = 8
    e = E[:, TUNE0 * DAY:(NV + NT) * DAY]
    if W.ndim == 3:
        W = np.repeat(W, DAY // S, 1)
        e = e.reshape(e.shape[0], -1, DAY, e.shape[2])
        return np.einsum('ndtm,ntm->ndt', e, W)
    return np.einsum('ntm,nm->nt', e, W).reshape(len(E), -1, DAY)


def ewa(E, S, eta):
    """EWA on the squared loss, one round = one day (per household: S = 1; per slot: S = 8 independent
    aggregations), loss per round = mean squared error of each expert over the round's half-hours.
    Weights for day d use days < d only; aggregation starts on validation day 0 with equal weights."""
    N, n, M = E.shape
    D = n // DAY
    R = E.reshape(N, D, S, DAY // S, M)
    L = np.zeros((N, S, M))
    out = np.zeros((N, D, S, DAY // S))
    Wd = np.zeros((N, D, S, M))
    for d in range(D):
        z = -eta * L
        w = np.exp(z - z.max(2, keepdims=True))
        w /= w.sum(2, keepdims=True)
        Wd[:, d] = w
        out[:, d] = np.einsum('nsrm,nsm->nsr', R[:, d], w)
        L += (R[:, d] ** 2).mean(2)
    return out.reshape(N, D, DAY), Wd


def run_vfree(cache, outpath, Vgrid=(3, 7, 14, 28), log=print, opts=None):
    """opts (confirmatory run, docs/07): fgc_static / ewa (default True, as in the pilot), online (MLPoly/BOA,
    default False), orig_weights (store M13-O test weights for turnover, default False)."""
    opts = dict(dict(fgc_static=True, ewa=True, online=False, orig_weights=False), **(opts or {}))
    if os.path.exists(outpath):
        log(f'{outpath} exists, skipping')
        return
    t0 = time.time()
    d = np.load(cache, allow_pickle=True)
    E = d['E'].astype(np.float64)
    lab4 = d['lab4']
    N, _, M = E.shape
    S = 8
    cum = Cum(E)
    out = {}
    J = slice(TUNE0 * DAY, (NV + NT) * DAY)
    for m in range(M):
        _pack(out, f'single{m}', E[:, J, m].reshape(N, -1, DAY), S)
    _pack(out, 'ew', E[:, J].mean(2).reshape(N, -1, DAY), S)
    # M1 Qin-static: per-household convex weights on all 28 validation days (all-day risk), frozen
    Wq = simplex_qp(norm_Q(cum.Q(0, NV)[1]))
    _pack(out, 'qin_static', static_err(E, Wq), S)
    out['qin_static|W'] = Wq
    # M6 static: FGC on slot risk of the validation days; (lam, gam) chosen by fitting on days 0..13 and scoring
    # days 14..27 (time split inside validation), then refitted on days 0..27 and frozen.
    glob = np.zeros(N, int)
    for nm, groups in ((('fgc_static_global', glob), ('fgc_static_cluster', lab4)) if opts['fgc_static'] else ()):
        Qfit = norm_Q(cum.Q(0, TUNE0)[0])
        sc = []
        for lam, g in FGC_GRID:
            W = fgc_weights(Qfit, groups, lam, g)
            e = static_err(E, W)[:, :NV - TUNE0]
            sc.append((e ** 2).mean())
        lam, g = FGC_GRID[int(np.argmin(sc))]
        W = fgc_weights(norm_Q(cum.Q(0, NV)[0]), groups, lam, g)
        _pack(out, nm, static_err(E, W), S)
        out[f'{nm}|theta'] = np.array([lam, g])
        out[f'{nm}|tune_curve'] = np.array(sc)
    # M7 EWA per household and per slot; eta tuned on days 14..27
    for nm, SS in ((('ewa_hh', 1), ('ewa_slot', S)) if opts['ewa'] else ()):
        sc, res = [], []
        for eta in ETAS:
            e, Wd = ewa(E, SS, eta)
            sc.append((e[:, TUNE0:NV] ** 2).mean())
            res.append((e, Wd))
        i = int(np.argmin(sc))
        e, Wd = res[i]
        _pack(out, nm, e[:, TUNE0:], S)
        out[f'{nm}|eta'] = ETAS[i]
        out[f'{nm}|tune_curve'] = np.array(sc)
        Wt = Wd[:, NV:]
        out[f'{nm}|wchg'] = np.abs(np.diff(Wt, axis=1)).sum(3).mean((1, 2))
    # MLPoly / BOA (parameter-free online aggregation, rpool.online), per household and per household x slot
    if opts['online']:
        from .online import run_online_confirm
        for meth in ('MLPoly', 'BOA'):
            for tag, SS in (('hh', 1), ('slot', S)):
                e, Wd = run_online_confirm(E, SS, meth)
                nm = f'{meth.lower()}_{tag}'
                _pack(out, nm, e[:, TUNE0:], S)
                Wt = np.broadcast_to(Wd[:, NV:], (N, NT, S, M)) if SS == 1 else Wd[:, NV:]
                out[f'{nm}|wchg'] = np.abs(np.diff(Wt, axis=1)).sum(3).mean((1, 2))
    # original protocol (M2-O SAP, RA-CV, M3-O Slot-SAP, M12-O SlotRA-CV) and M13-O AdaptV-SlotRA
    daily = {}
    for V in Vgrid:
        r = run_original(E, lab4, V, cum=cum, store_w=opts['orig_weights'])
        if opts['orig_weights']:
            out[f'orig_SlotRA-CV_V{V}|W_t'] = r['W_t'].astype(np.float16)        # (N, 28, S, M) test days
        lb = r['lookback']
        for m in ('SAP', 'RA-CV', 'Slot-SAP', 'SlotRA-CV'):
            out[f'orig_{m}_V{V}|sse_t'] = r['sse_d'][m][:, lb:]       # (N, 28) test days
            out[f'orig_{m}_V{V}|sae_t'] = r['sae_d'][m][:, lb:]
            out[f'orig_{m}_V{V}|sse_s'] = r['sse_s'][m]
        out[f'orig_V{V}|acv'] = r['acv']
        out[f'orig_V{V}|abcv'] = np.array(r['abcv'])
        daily[V] = r['sse_d']['SlotRA-CV']
        out[f'orig_SlotRA-CV_V{V}|sse_pre'] = daily[V]
        out[f'orig_SlotRA-CV_V{V}|sae_pre'] = r['sae_d']['SlotRA-CV']
    a, ch = adaptive_v(daily)
    out['orig_AdaptV|sse_t'] = a
    out['orig_AdaptV|choice'] = ch
    if opts['orig_weights']:                       # M13-O turnover incl. V switches
        Vs = sorted(Vgrid)
        Ws = np.stack([out[f'orig_SlotRA-CV_V{V}|W_t'].astype(np.float32) for V in Vs])
        vi = np.searchsorted(np.array(Vs), ch)
        Wa = Ws[vi, np.arange(N)[:, None], np.arange(NT)[None]]
        out['orig_AdaptV|wchg'] = np.abs(np.diff(Wa, axis=1)).sum(3).mean((1, 2))
        out['orig_AdaptV|sae_t'] = np.stack([out[f'orig_SlotRA-CV_V{V}|sae_pre'][:, 7:] for V in Vs])[
            vi, np.arange(N)[:, None], np.arange(NT)[None]]
    np.savez_compressed(outpath, **out)
    log(f'vfree done {outpath} ({time.time() - t0:.0f}s)')
