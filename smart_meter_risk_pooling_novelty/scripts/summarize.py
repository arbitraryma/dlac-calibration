"""Collect pilot outputs -> tables (results/tables/*.csv, *.md).

  python scripts/summarize.py --config configs/pilot.yaml

Per (dataset, window): every method's per-household test arrays; metrics; adaptive-V / joint (M20) methods;
paired moving-block bootstrap CIs over dates; daily-origin DM tests per household (BH 5 %).
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import yaml
from scipy import stats

NV, NT, TUNE0, DAY, S = 28, 28, 14, 48, 8
JT = slice(NV - TUNE0, NV + NT - TUNE0)      # test part of the 42-day arrays
LB = 7
PEAK_SLOT = 6
B_BOOT, BLOCK = 2000, 7


# ------------------------------------------------------------------ loading
def load_window(cfg, ds, w):
    root = os.path.join(cfg['out_dir'], f'{ds}_w{w}')
    c = np.load(os.path.join(cfg['cache_dir'], f'{ds}_w{w}.npz'), allow_pickle=True)
    meta = dict(tvar=c['tvar'].astype(float), tmad=c['tmad'].astype(float), sd=c['sd_load'].astype(float),
                mean_load=c['mean_load'].astype(float), N=len(c['tvar']), lab4=c['lab4'])
    M = {}                       # name -> dict(test=(N,28) daily sse, test_ae=(N,28), slot=(N,S), all=(N,42)|None, ...)
    vf = np.load(os.path.join(root, 'vfree.npz'))
    def add(name, f, key, V=None, extra=None):
        r = dict(test=f[f'{key}|sse_d'][:, JT], test_ae=f[f'{key}|sae_d'][:, JT], slot=f[f'{key}|sse_s'],
                 slot_ae=f[f'{key}|sae_s'], all=f[f'{key}|sse_d'], V=V)
        for k in ('bias', 'wchg'):
            if f'{key}|{k}' in f.files:
                r[k] = f[f'{key}|{k}']
        if f'{key}|sse_full' in f.files:
            r['full'] = f[f'{key}|sse_full']
        r.update(extra or {})
        M[name] = r
    for m in range(5):
        add(f'single{m}', vf, f'single{m}')
    for key, name in [('ew', 'M0 EW'), ('qin_static', 'M1 Qin-static'), ('fgc_static_global', 'M6s FGC-static global'),
                      ('fgc_static_cluster', 'M6s FGC-static cluster'), ('ewa_hh', 'M7 EWA-hh'),
                      ('ewa_slot', 'M7 EWA-slot')]:
        add(name, vf, key)
    for V in cfg['V_grid']:
        for m, name in [('SAP', 'M2-O SAP'), ('RA-CV', 'RA-CV-O'), ('Slot-SAP', 'M3-O Slot-SAP'),
                        ('SlotRA-CV', 'M12-O SlotRA-CV')]:
            k = f'orig_{m}_V{V}'
            M[f'{name}@V{V}'] = dict(test=vf[f'{k}|sse_t'], test_ae=vf[f'{k}|sae_t'], slot=vf[f'{k}|sse_s'], V=V)
    M['M13-O AdaptV-SlotRA'] = dict(test=vf['orig_AdaptV|sse_t'], choice=vf['orig_AdaptV|choice'])
    for V in cfg['V_grid']:
        vdir = os.path.join(root, f'V{V}')
        for fp in sorted(glob.glob(os.path.join(vdir, 'fam_*.npz'))):
            fam = os.path.basename(fp)[4:-4].replace('__', '|')
            f = np.load(fp)
            rules = sorted({k.split('|')[0] for k in f.files if '|' in k and k.split('|')[0] in
                            ('fixed', 'glob', 'slot', 'hh', 'hh_shr', 'b_only', 'a_only')})
            for rule in rules:
                add(f'{fam}:{rule}@V{V}', f, rule, V, extra=dict(choice=f[f'{rule}|choice'], grid=f['grid']))
        for fp in sorted(glob.glob(os.path.join(vdir, 'adaptive_*.npz'))):
            fam = os.path.basename(fp)[9:-4].replace('__', '|')
            f = np.load(fp)
            add(f'{fam}:tree@V{V}', f, 'tree', V, extra=dict(depth=int(f['depth']), tree=str(f['tree_text'])))
    # adaptive V (uniform protocol) and M20 joint selection, from daily SSE incl. the 7 days before the test
    def adapt(opts):
        Ds = [M[o]['all'][:, JT.start - LB:] for o in opts]            # (N, LB + NT)
        D = np.stack(Ds)
        out = np.zeros((meta['N'], NT)); ch = np.zeros((meta['N'], NT), int)
        for i in range(NT):
            pick = np.argmin(D[:, :, i:i + LB].sum(2), 0)
            out[:, i] = D[pick, np.arange(meta['N']), LB + i]
            ch[:, i] = pick
        return out, ch
    Vs = cfg['V_grid']
    combos = {'AdaptV Slot-SAP (U)': [f'slot_sap:fixed@V{V}' for V in Vs],
              'AdaptV two-way cluster (U, M13-U)': [f'tw|cluster|cur:glob@V{V}' for V in Vs],
              'AdaptV two-way global (U)': [f'tw|global|cur:glob@V{V}' for V in Vs],
              'AdaptV two-way riskS-primary (U)': [f'tw|riskS|R3|28|1.0|ref:glob@V{V}' for V in Vs],
              'M20 joint V x {none, two-way global}': [f'slot_sap:fixed@V{V}' for V in Vs] +
                                                    [f'tw|global|cur:glob@V{V}' for V in Vs]}
    for name, opts in combos.items():
        if all(o in M for o in opts):
            t, ch = adapt(opts)
            M[name] = dict(test=t, choice=ch, opts=opts)
    return meta, M


# ------------------------------------------------------------------ metrics
def nmse(r, meta):
    return r['test'].sum(1) / (NT * DAY) / meta['tvar']


def metrics(name, r, meta, ref, best):
    x = nmse(r, meta)
    out = dict(method=name, nmse=x.mean(), vs_best=x.mean() / best.mean(), vs_ref=x.mean() / ref.mean())
    hr = x / ref
    out.update(median_hh_ratio=np.median(hr), win_rate=(x < ref).mean(), worst5=np.quantile(hr, 0.95),
               max_ratio=hr.max(), rmse_kwh=np.sqrt((r['test'].sum(1) / (NT * DAY) * meta['sd'] ** 2).mean()))
    if 'test_ae' in r:
        mae = r['test_ae'].sum(1) / (NT * DAY)
        out.update(mae_norm=(mae / meta['tmad']).mean(), mae_kwh=(mae * meta['sd']).mean())
    if 'slot' in r:
        out['peak_nmse'] = (r['slot'][:, PEAK_SLOT] / (NT * DAY / S) / meta['tvar']).mean()
    for k in ('bias', 'wchg'):
        if k in r:
            out[k] = float(np.mean(np.abs(r[k])) if k == 'bias' else np.mean(r[k]))
    return out


def day_agg(r, meta):
    """(28,) contribution of each test day to mean nMSE (sum over households of sse / (NT*48*tvar) / N)."""
    return (r['test'] / (NT * DAY) / meta['tvar'][:, None]).sum(0) / meta['N']


def block_idx(rng, n=NT, L=BLOCK, B=B_BOOT):
    starts = rng.integers(0, n - L + 1, size=(B, int(np.ceil(n / L))))
    return (starts[:, :, None] + np.arange(L)).reshape(B, -1)[:, :n]


def dm_daily(sa, sb, lag=3):
    d = sa - sb                                        # (N, T) daily loss differentials
    T = d.shape[1]
    dbar = d.mean(1)
    dc = d - dbar[:, None]
    v = (dc ** 2).mean(1)
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (dc[:, k:] * dc[:, :-k]).sum(1) / T
    st = dbar / np.sqrt(np.maximum(v, 1e-300) / T) * np.sqrt((T - 1) / T)
    p = 2 * stats.t.sf(np.abs(st), T - 1)
    return st, p


def bh(p, q=0.05):
    n = len(p); o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, n + 1) / n
    rej = np.zeros(n, bool)
    if ok.any():
        rej[o[:np.max(np.where(ok)[0]) + 1]] = True
    return rej


# ------------------------------------------------------------------ main
def comparisons(Vs):
    """(label, A, B) primary matched comparisons per V (A / B < 1 means A better)."""
    C = []
    for V in Vs:
        v = f'@V{V}'
        C += [
            ('Q1 rolling vs static: SAP vs Qin-static', f'sap:fixed{v}', 'M1 Qin-static'),
            ('Q1 slot vs series: Slot-SAP vs SAP', f'slot_sap:fixed{v}', f'sap:fixed{v}'),
            ('Q2 ridge->EW vs Slot-SAP', f'ridge_ew:glob{v}', f'slot_sap:fixed{v}'),
            ('Q2 ridge->pooled w vs Slot-SAP', f'ridge_pool:glob{v}', f'slot_sap:fixed{v}'),
            ('Q2 shrink->diag vs Slot-SAP', f'shr_diag:glob{v}', f'slot_sap:fixed{v}'),
            ('Q2 LW cov vs Slot-SAP', f'lw_cov:fixed{v}', f'slot_sap:fixed{v}'),
            ('Q2 FGC global vs Slot-SAP', f'fgc_global:glob{v}', f'slot_sap:fixed{v}'),
            ('Q3 b-only global vs ridge->pooled w', f'tw|global|cur:b_only{v}', f'ridge_pool:glob{v}'),
            ('Q3 two-way global vs ridge->pooled w', f'tw|global|cur:glob{v}', f'ridge_pool:glob{v}'),
            ('Q3 two-way cluster (M12-U) vs ridge->pooled w', f'tw|cluster|cur:glob{v}', f'ridge_pool:glob{v}'),
            ('Q3 two-way global vs FGC global', f'tw|global|cur:glob{v}', f'fgc_global:glob{v}'),
            ('Q3 two-way global vs shrink->diag', f'tw|global|cur:glob{v}', f'shr_diag:glob{v}'),
            ('Q3 a-only (all-day) vs Slot-SAP', f'tw|global|cur:a_only{v}', f'slot_sap:fixed{v}'),
            ('Q4 riskK-primary vs global (b-only, ref)', f'tw|riskK|R3|28|30|ref:b_only{v}', f'tw|global|ref:b_only{v}'),
            ('Q4 riskK-primary vs randK30 (b-only, ref)', f'tw|riskK|R3|28|30|ref:b_only{v}', f'tw|randK30s0|ref:b_only{v}'),
            ('Q4 riskK-primary vs cluster (b-only, ref)', f'tw|riskK|R3|28|30|ref:b_only{v}', f'tw|cluster|ref:b_only{v}'),
            ('Q4 riskS-primary vs global (b-only, ref)', f'tw|riskS|R3|28|1.0|ref:b_only{v}', f'tw|global|ref:b_only{v}'),
            ('Q4 riskS-primary vs global (two-way, ref)', f'tw|riskS|R3|28|1.0|ref:glob{v}', f'tw|global|ref:glob{v}'),
            ('Q4 riskS-primary vs cluster (two-way, ref)', f'tw|riskS|R3|28|1.0|ref:glob{v}', f'tw|cluster|ref:glob{v}'),
            ('Q4 riskS (cur) vs global (two-way, cur)', f'tw|riskS|R3|28|1.0|cur:glob{v}', f'tw|global|cur:glob{v}'),
            ('Q4 cluster vs global (two-way, cur)', f'tw|cluster|cur:glob{v}', f'tw|global|cur:glob{v}'),
            ('Q4 cluster vs random partition (two-way, cur)', f'tw|cluster|cur:glob{v}', f'tw|randpart0|cur:glob{v}'),
            ('Q4 ref source vs cur source (global two-way)', f'tw|global|ref:glob{v}', f'tw|global|cur:glob{v}'),
            ('Q5 M17 household (hh_shr) vs shared (global target)', f'tw|global|cur:hh_shr{v}', f'tw|global|cur:glob{v}'),
            ('Q5 M17 household (pure) vs shared (global target)', f'tw|global|cur:hh{v}', f'tw|global|cur:glob{v}'),
            ('Q5 M18 slot vs shared (global target)', f'tw|global|cur:slot{v}', f'tw|global|cur:glob{v}'),
            ('Q5 M19 tree vs shared (global target)', f'tw|global|cur:tree{v}', f'tw|global|cur:glob{v}'),
            ('Q5 M19 tree vs shared (cluster target)', f'tw|cluster|cur:tree{v}', f'tw|cluster|cur:glob{v}'),
            ('Q5 M17 hh_shr vs shared (cluster target)', f'tw|cluster|cur:hh_shr{v}', f'tw|cluster|cur:glob{v}'),
            ('Q5 M18 slot vs shared (cluster target)', f'tw|cluster|cur:slot{v}', f'tw|cluster|cur:glob{v}'),
            ('Q0 M12-U vs M12-O (protocol)', f'tw|cluster|cur:glob{v}', f'M12-O SlotRA-CV{v}'),
            ('Q2 EWA-slot vs Slot-SAP', 'M7 EWA-slot', f'slot_sap:fixed{v}'),
        ]
    C += [('Q6 M20 joint vs AdaptV Slot-SAP', 'M20 joint V x {none, two-way global}', 'AdaptV Slot-SAP (U)'),
          ('Q6 M20 joint vs AdaptV two-way global', 'M20 joint V x {none, two-way global}', 'AdaptV two-way global (U)'),
          ('Q6 M20 joint vs M13-O AdaptV-SlotRA', 'M20 joint V x {none, two-way global}', 'M13-O AdaptV-SlotRA'),
          ('Q6 AdaptV two-way cluster (U) vs M13-O', 'AdaptV two-way cluster (U, M13-U)', 'M13-O AdaptV-SlotRA'),
          ('Q6 AdaptV two-way global vs AdaptV Slot-SAP', 'AdaptV two-way global (U)', 'AdaptV Slot-SAP (U)'),
          ('Q6 AdaptV riskS vs AdaptV two-way global', 'AdaptV two-way riskS-primary (U)', 'AdaptV two-way global (U)')]
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/pilot.yaml')
    ap.add_argument('--tables', default='results/tables')
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    os.makedirs(a.tables, exist_ok=True)
    rows, comp_rows, dm_rows, boot_store = [], [], [], {}
    rng = np.random.default_rng(12345)
    wins = [(ds, w) for ds, sp in cfg['datasets'].items() for w in sp['windows']]
    for ds, w in wins:
        if not os.path.exists(os.path.join(cfg['out_dir'], f'{ds}_w{w}', 'vfree.npz')):
            print('missing', ds, w); continue
        meta, M = load_window(cfg, ds, w)
        singles = {m: nmse(M[f'single{m}'], meta) for m in range(5)}
        jb = min(singles, key=lambda m: singles[m].mean())
        best = singles[jb]
        for name, r in M.items():
            Vr = r.get('V')
            ref_name = f'slot_sap:fixed@V{Vr}' if Vr else 'slot_sap:fixed@V14'
            ref = nmse(M[ref_name], meta) if ref_name in M else best
            row = metrics(name, r, meta, ref, best)
            row.update(dataset=ds, window=w, V=Vr if Vr else 0, best_single=int(jb), N=meta['N'])
            rows.append(row)
        idx = block_idx(rng)
        for lab, A, B in comparisons(cfg['V_grid']):
            if A not in M or B not in M:
                continue
            da, db = day_agg(M[A], meta), day_agg(M[B], meta)
            boot = da[idx].sum(1) / db[idx].sum(1)
            boot_store[(ds, w, lab, A)] = (da, db)
            st, p = dm_daily(M[A]['test'], M[B]['test'])
            rej = bh(p)
            V = A.split('@V')[-1] if '@V' in A else '-'
            comp_rows.append(dict(dataset=ds, window=w, V=V, comparison=lab, A=A, B=B, ratio=da.sum() / db.sum(),
                                  lo=np.quantile(boot, 0.025), hi=np.quantile(boot, 0.975),
                                  hh_win=(nmse(M[A], meta) < nmse(M[B], meta)).mean(),
                                  dm_better=(rej & (st < 0)).mean(), dm_worse=(rej & (st > 0)).mean()))
        print(ds, w, 'done', len(M), 'methods', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.tables, 'pilot_per_window.csv'), index=False)
    cp = pd.DataFrame(comp_rows)
    cp.to_csv(os.path.join(a.tables, 'pilot_comparisons_per_window.csv'), index=False)
    # pooled (geo-mean over windows) comparisons with block-bootstrap CI: London {2,6,7}; Ausgrid {3,6} and {7}
    scopes = {'london': [('london', w) for w in cfg['datasets']['london']['windows']],
              'ausgrid_w3_w6': [('ausgrid', 3), ('ausgrid', 6)], 'ausgrid_w7': [('ausgrid', 7)]}
    pooled = []
    for sc, ws in scopes.items():
        for lab, A, B in comparisons(cfg['V_grid']):
            keys = [(ds, w, lab, A) for ds, w in ws if (ds, w, lab, A) in boot_store]
            if not ws or len(keys) != len(ws):
                continue
            lr = np.zeros(B_BOOT); pt = 0.0
            for kk in keys:
                da, db = boot_store[kk]
                idx = block_idx(rng)
                lr += np.log(da[idx].sum(1) / db[idx].sum(1))
                pt += np.log(da.sum() / db.sum())
            n = len(keys)
            V = A.split('@V')[-1] if '@V' in A else '-'
            sub = cp[(cp.comparison == lab) & (cp.A == A) & cp.apply(lambda r: (r.dataset, r.window) in ws, axis=1)]
            pooled.append(dict(scope=sc, V=V, comparison=lab, A=A, B=B, ratio=np.exp(pt / n),
                               lo=np.exp(np.quantile(lr / n, 0.025)), hi=np.exp(np.quantile(lr / n, 0.975)),
                               p_boot=min(1.0, 2 * min((lr <= 0).mean(), (lr >= 0).mean())),
                               hh_win=sub.hh_win.mean(), dm_better=sub.dm_better.mean(), dm_worse=sub.dm_worse.mean()))
    pdf = pd.DataFrame(pooled)
    # Holm within each (scope, question block Q1..Q6, V)
    pdf['q'] = pdf.comparison.str[:2]
    pdf['p_holm'] = np.nan
    for _, g in pdf.groupby(['scope', 'q', 'V']):
        o = g.p_boot.sort_values()
        m = len(o)
        adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * o.values))
        pdf.loc[o.index, 'p_holm'] = adj
    pdf.to_csv(os.path.join(a.tables, 'pilot_comparisons_pooled.csv'), index=False)
    # main table: geo-mean vs best single over scope windows
    gm = lambda x: float(np.exp(np.log(x).mean()))
    df['scope'] = df.apply(lambda r: 'london' if r.dataset == 'london' else
                           ('ausgrid_w7' if r.window == 7 else 'ausgrid_w3_w6'), axis=1)
    main = df.groupby(['scope', 'method', 'V']).agg(n_win=('window', 'nunique'), vs_best=('vs_best', gm),
                                                    vs_slotsap=('vs_ref', gm), median_hh=('median_hh_ratio', 'mean'),
                                                    win_rate=('win_rate', 'mean'), worst5=('worst5', 'mean'),
                                                    max_ratio=('max_ratio', 'max'), rmse_kwh=('rmse_kwh', 'mean'),
                                                    mae_norm=('mae_norm', 'mean'), mae_kwh=('mae_kwh', 'mean'),
                                                    peak=('peak_nmse', 'mean'), bias=('bias', 'mean'),
                                                    wchg=('wchg', 'mean')).reset_index()
    main.to_csv(os.path.join(a.tables, 'pilot_main.csv'), index=False)
    print('tables written to', a.tables)


if __name__ == '__main__':
    main()
