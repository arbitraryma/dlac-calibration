"""Statistical reanalysis for the Applied Energy revision (reads results/extract/*; no recalibration).

Inference: paired moving-block bootstrap over test days within each window (block length L = 7, B = 2000, the same
day indices for every arm), windows resampled independently and pooled; basic 95 % intervals, as in the original
protocol. Statistics are ratios / differences of pooled means over (unit, day, half-hour).

Outputs (results/analysis/):
  arms.csv            absolute metrics per (root, dataset, backbone, level, arm): coverage, lower/upper miss, IS,
                      width, unit RMSCE, SCE_max (disagreement deciles), decision metrics
  contrasts.csv       paired contrasts (IS ratio, dRMSCE, dSCE, d decision loss) with basic 95 % CIs
  interaction.csv     factorial interaction  L(DLAC) - L(L1) - L(L2) + L(Global-CP)  for IS, RMSCE, SCE_max
                      (IS as % of Global-CP IS), with CIs
  hetero_*.csv        unit-level distributions of DLAC benefits (see hetero())
  econ.csv            decision metrics and cost contrasts per cost ratio
"""
import os, sys
import numpy as np
import pandas as pd

AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(AE, 'results', 'extract')
OUT = os.path.join(AE, 'results', 'analysis')
B, L, SEED = 2000, 7, 20261213
DAYS = 28
SH = 48
NAME = {'M00': 'Native', 'M01': 'Global-CP', 'M03': 'Global-CP + L2', 'M04': 'Native + L2', 'M09': 'Global-CP + L1',
        'M12': 'DLAC', 'S-fitd': 'Cond. scale + global q', 'S-fitd+B': 'Cond. scale + global q + L2',
        'S-fitnu': 'Cond. scale (nu) + global q', 'S-fitnu+B': 'Cond. scale (nu) + global q + L2',
        'M05': 'ACI', 'AgACI': 'AgACI', 'M06': 'Conformal PID', 'PID-SC': 'PID with scorecaster', 'M07': 'CQR',
        'CC': 'Conditional CP', 'CC+B': 'Conditional CP + L2', 'A1': 'Level-only localisation',
        'A1+B': 'Level-only localisation + L2', 'M14': 'M14 (historical, pooling)', 'M11': 'M11 (historical)'}
CORE4 = ['M01', 'M09', 'M03', 'M12']


def block_weights(rng, nb, n=DAYS, l=L):
    """(nb, n) day multiplicities of moving-block resamples (block length l, ceil(n/l) blocks, truncated to n)."""
    k = int(np.ceil(n / l))
    W = np.zeros((nb, n))
    st = rng.integers(0, n - l + 1, size=(nb, k))
    for b in range(nb):
        idx = np.concatenate([np.arange(x, x + l) for x in st[b]])[:n]
        np.add.at(W[b], idx, 1.0)
    return W


class Group:
    """one (root, ds, bb, lev). Every statistic is evaluated for a set of day-weight matrices {cell: (R, 28)}
    (R = 1 for the full sample, R = B for the bootstrap), returning an (R,) array; same weights for every arm."""

    COLS = ['wk', 'wd', 'dl', 'sh_n', 'sh', 'ex', 'pl', 'ph', 'mlo', 'mhi']

    def __init__(self, day, miss, strata, key):
        self.key = key
        self.cells = sorted(day.cell.unique())
        self.lev = float(day.lev.iloc[0])
        self.N = {c: int(day[day.cell == c].N.iloc[0]) for c in self.cells}
        self.arms = sorted(day.method.unique())
        self.D = {}
        for (c, m), g in day.groupby(['cell', 'method']):
            g = g.sort_values('day')
            self.D[(c, m)] = {k: g[k].values.astype(float) for k in self.COLS if k in g}
        self.miss = miss
        self.st = strata

    def weights(self, rng=None):
        if rng is None:
            return {c: np.ones((1, DAYS)) for c in self.cells}
        return {c: block_weights(rng, B) for c in self.cells}

    def mean(self, arm, col, Wt):
        num = den = 0.0
        for c in self.cells:
            g = self.D.get((c, arm))
            if g is None or col not in g:
                return np.full(next(iter(Wt.values())).shape[0], np.nan)
            num = num + self.N[c] * (Wt[c] @ g[col]); den = den + self.N[c] * Wt[c].sum(1)
        return num / den

    def rmsce(self, arm, Wt):
        sq, n = 0.0, 0
        for c in self.cells:
            mm = self.miss.get((c, arm))
            if mm is None:
                return np.full(next(iter(Wt.values())).shape[0], np.nan)
            cov = 1 - (Wt[c] @ mm) / (SH * Wt[c].sum(1))[:, None]          # (R, N)
            sq = sq + ((cov - self.lev) ** 2).sum(1); n += mm.shape[1]
        return 100 * np.sqrt(sq / n)

    def sce(self, arm, Wt):
        cv = n = 0.0
        for c in self.cells:
            s = self.st.get((c, arm))
            if s is None:
                return np.full(next(iter(Wt.values())).shape[0], np.nan)
            cv = cv + Wt[c] @ s[0]; n = n + Wt[c] @ s[1]
        with np.errstate(invalid='ignore', divide='ignore'):
            return 100 * np.nanmax(np.abs(cv / np.where(n > 0, n, np.nan) - self.lev), axis=1)

    def stats(self, arm, Wt):
        m = lambda col: self.mean(arm, col, Wt)
        return dict(cov=100 * (1 - (m('mlo') + m('mhi')) / SH), miss_lo=100 * m('mlo') / SH,
                    miss_hi=100 * m('mhi') / SH, IS=m('wk') / SH, width=m('wd') / SH, rmsce=self.rmsce(arm, Wt),
                    sce=self.sce(arm, Wt), dl=m('dl') / SH, short_freq=100 * m('sh_n') / SH, short=m('sh') / SH,
                    surplus=m('ex') / SH, pl=m('pl') / SH, ph=m('ph') / SH)


def basic(est, boot):
    boot = np.asarray(boot, float)
    boot = boot[np.isfinite(boot)]
    if len(boot) < 10 or not np.isfinite(est):
        return np.nan, np.nan, np.nan, np.nan
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return 2 * est - hi, 2 * est - lo, lo, hi


CONTRASTS = [('M09', 'M01'), ('M03', 'M01'), ('M12', 'M03'), ('M12', 'M09'), ('M12', 'M01'),
             ('S-fitd', 'M01'), ('M09', 'S-fitd'), ('S-fitd+B', 'M03'), ('M12', 'S-fitd+B'),
             ('S-fitnu', 'M01'), ('S-fitnu+B', 'M03'), ('M12', 'S-fitnu+B'),
             ('M04', 'M00'), ('M12', 'M04'), ('M12', 'M00'), ('M03', 'M04'),
             ('M12', 'M05'), ('M12', 'AgACI'), ('M12', 'M06'), ('M12', 'PID-SC'), ('M12', 'M07'), ('M12', 'CC'),
             ('M12', 'CC+B'), ('M12', 'A1+B')]


def analyse_group(G, rng):
    arms_rows, con_rows, int_rows = [], [], []
    W1, WB = G.weights(), G.weights(rng)
    present = [a for a in G.arms if a in NAME]
    full = {a: {k: v[0] for k, v in G.stats(a, W1).items()} for a in present}
    boots = {a: G.stats(a, WB) for a in present}
    for a in present:
        arms_rows.append(dict(**G.key, arm=a, name=NAME[a], **full[a]))
    fr = lambda x, y: x / y
    fd = lambda x, y: x - y
    for a, b in CONTRASTS:
        if a not in full or b not in full:
            continue
        row = dict(**G.key, arm=a, ref=b, arm_name=NAME[a], ref_name=NAME[b])
        for m, f in (('IS', fr), ('dl', fr), ('rmsce', fd), ('sce', fd), ('cov', fd), ('width', fr),
                     ('short_freq', fd), ('short', fr), ('surplus', fr), ('pl', fr)):
            est = f(full[a][m], full[b][m])
            lo, hi, plo, phi = basic(est, f(boots[a][m], boots[b][m]))
            row.update({m: est, f'{m}_lo': lo, f'{m}_hi': hi, f'{m}_plo': plo, f'{m}_phi': phi})
        con_rows.append(row)
    if all(a in full for a in CORE4):
        row = dict(**G.key)
        for m in ('IS', 'rmsce', 'sce', 'dl'):
            rel = m in ('IS', 'dl')
            f = lambda s: (100 * (s['M12'][m] - s['M09'][m] - s['M03'][m] + s['M01'][m]) / s['M01'][m]) if rel \
                else (s['M12'][m] - s['M09'][m] - s['M03'][m] + s['M01'][m])
            est = f(full)
            lo, hi, plo, phi = basic(est, f(boots))
            row.update({f'int_{m}': est, f'int_{m}_lo': lo, f'int_{m}_hi': hi, f'int_{m}_plo': plo,
                        f'int_{m}_phi': phi})
        int_rows.append(row)
    return arms_rows, con_rows, int_rows


def load_root(root):
    day = pd.read_parquet(os.path.join(EX, f'day_{root}.parquet'))
    miss = np.load(os.path.join(EX, f'miss_{root}.npz'))
    stp = os.path.join(EX, f'strata_{root}.parquet')
    st = pd.read_parquet(stp, filters=[('family', '==', 'd')]) if os.path.exists(stp) else None
    return day, miss, st


def run_main(roots):
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    A, C, I = [], [], []
    for root in roots:
        day, miss, st = load_root(root)
        mkeys = {}
        for k in miss.files:
            cell, bb, lev, m = k.split('|')
            mkeys.setdefault((bb, float(lev)), {})[(cell, m)] = miss[k]
        sdict = {}
        if st is not None:
            for (cell, bb, lev, m), g in st.groupby(['cell', 'bb', 'lev', 'method']):
                g = g.sort_values(['bin', 'day'])
                nb = g.bin.max() + 1
                cv = g['cov'].values.reshape(nb, -1).T; n = g['n'].values.reshape(nb, -1).T
                sdict.setdefault((bb, float(lev)), {})[(cell, m)] = (cv, n)
        for (ds, bb, lev), g in day.groupby(['ds', 'bb', 'lev']):
            key = dict(root=root, ds=ds, bb=bb, lev=float(lev), n_windows=g.cell.nunique(),
                       n_units=int(g.groupby('cell').N.first().sum()))
            msub = {k: v for k, v in mkeys.get((bb, float(lev)), {}).items() if k[0].startswith(ds + '_')}
            ssub = {k: v for k, v in sdict.get((bb, float(lev)), {}).items() if k[0].startswith(ds + '_')}
            G = Group(g, msub, ssub, key)
            a, c, i = analyse_group(G, rng)
            A += a; C += c; I += i
            print(root, ds, bb, lev, flush=True)
    sfx = '_'.join(roots)
    pd.DataFrame(A).to_csv(os.path.join(OUT, f'arms_{sfx}.csv'), index=False)
    pd.DataFrame(C).to_csv(os.path.join(OUT, f'contrasts_{sfx}.csv'), index=False)
    pd.DataFrame(I).to_csv(os.path.join(OUT, f'interaction_{sfx}.csv'), index=False)


def hetero(roots, pairs=(('M12', 'M03'), ('M12', 'M01'), ('M09', 'M01'), ('M03', 'M01'))):
    """unit-level benefits. unit-window level: IS per half-hour of each (unit, window); unit level: pooled over the
    windows in which the unit appears. Relative difference uses a floor of 5 % of the median reference IS."""
    rows, q_rows, worst = [], [], []
    for root in roots:
        U = pd.read_parquet(os.path.join(EX, f'unit_{root}.parquet'),
                            columns=['cell', 'ds', 'w', 'bb', 'lev', 'method', 'unit', 'wk', 'dl', 'mlo', 'mhi',
                                     'mean_load', 'sd_load', 'ndays'])
        for (ds, bb, lev), g in U.groupby(['ds', 'bb', 'lev']):
            P = g.pivot_table(index=['cell', 'unit'], columns='method', values='wk', aggfunc='first')
            Dl = g.pivot_table(index=['cell', 'unit'], columns='method', values='dl', aggfunc='first')
            Mi = g.pivot_table(index=['cell', 'unit'], columns='method', values=['mlo', 'mhi'], aggfunc='first')
            meta = g[g.method == 'M01'].set_index(['cell', 'unit'])[['mean_load', 'sd_load', 'ndays']]
            for a, b in pairs:
                if a not in P or b not in P:
                    continue
                d = (P[a] - P[b]) / (SH * DAYS)
                ref = P[b] / (SH * DAYS)
                rel = d / np.maximum(ref, 0.05 * ref.median())
                # unit level (pooled over windows)
                uu = pd.DataFrame({'a': P[a], 'b': P[b]}).groupby(level='unit').sum()
                urel = (uu.a - uu.b) / np.maximum(uu.b, 0.05 * uu.b.median())
                ddl = (Dl[a] - Dl[b]) / (SH * DAYS) if a in Dl and b in Dl else None
                cov_b = 1 - (Mi['mlo'][b] + Mi['mhi'][b]) / (SH * DAYS)
                rows.append(dict(root=root, ds=ds, bb=bb, lev=lev, arm=a, ref=b, n_unit_windows=len(d),
                                 n_units=len(uu), mean_abs_diff=d.mean(), median_abs_diff=d.median(),
                                 mean_rel=rel.mean(), median_rel=rel.median(),
                                 q05_rel=rel.quantile(0.05), q25_rel=rel.quantile(0.25), q75_rel=rel.quantile(0.75),
                                 q95_rel=rel.quantile(0.95), q99_rel=rel.quantile(0.99), max_rel=rel.max(),
                                 win_rate_unit_window=float((d < 0).mean()), worse_5pct=float((rel > 0.05).mean()),
                                 worse_20pct=float((rel > 0.20).mean()),
                                 win_rate_unit=float((uu.a < uu.b).mean()), median_rel_unit=urel.median(),
                                 dl_win_rate=float((ddl < 0).mean()) if ddl is not None else np.nan,
                                 top1_share_of_total_diff=float(d.max() / d.sum()) if d.sum() > 0 else np.nan))
                # dependence on unit descriptors (quintiles)
                X = pd.DataFrame({'rel': rel, 'win': (d < 0).astype(float)}).join(meta)
                X['cv'] = X.sd_load / X.mean_load
                X['ref_IS'] = ref
                X['ref_cov_err'] = (cov_b - lev).abs() * 100
                for v in ('mean_load', 'cv', 'ref_IS', 'ref_cov_err'):
                    qq = pd.qcut(X[v].rank(method='first'), 5, labels=False)
                    for qi, gg in X.groupby(qq):
                        q_rows.append(dict(root=root, ds=ds, bb=bb, lev=lev, arm=a, ref=b, var=v, quintile=int(qi) + 1,
                                           var_median=float(X[v][qq == qi].median()), median_rel=gg.rel.median(),
                                           win_rate=gg.win.mean(), n=len(gg)))
                top = rel.sort_values(ascending=False).head(5)
                for (cell, unit), r in top.items():
                    worst.append(dict(root=root, ds=ds, bb=bb, lev=lev, arm=a, ref=b, cell=cell, unit=unit, rel=r,
                                      abs_diff=d.loc[(cell, unit)], ref_IS=ref.loc[(cell, unit)],
                                      share_of_total=d.loc[(cell, unit)] / d.sum() if d.sum() != 0 else np.nan))
            print('hetero', root, ds, bb, lev, flush=True)
    sfx = '_'.join(roots)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'hetero_{sfx}.csv'), index=False)
    pd.DataFrame(q_rows).to_csv(os.path.join(OUT, f'hetero_quintiles_{sfx}.csv'), index=False)
    pd.DataFrame(worst).to_csv(os.path.join(OUT, f'hetero_worst_{sfx}.csv'), index=False)


if __name__ == '__main__':
    what, roots = sys.argv[1], sys.argv[2:]
    os.makedirs(OUT, exist_ok=True)
    if what == 'main':
        run_main(roots)
    elif what == 'hetero':
        hetero(roots)
