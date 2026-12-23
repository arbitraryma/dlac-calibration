"""Markdown tables for docs/conformal/01_PILOT_RESULTS.md, generated from results/conformal/tables/*.csv.
  python scripts/conformal_report_tables.py  -> results/conformal/tables/report_fragments.md"""
import pandas as pd

T = 'results/conformal/tables'
a = pd.read_csv(f'{T}/scope_summary.csv')
v = pd.read_csv(f'{T}/go_nogo_all.csv')
b = pd.read_csv(f'{T}/bootstrap_ratios.csv')
per = pd.read_csv(f'{T}/per_window.csv')
SC = ['london', 'ausgrid (all 8 windows)', 'ausgrid (excl. w7)']
TT = {'london': 'London (8 windows, N ≈ 3,960)', 'ausgrid (all 8 windows)': 'Ausgrid, all 8 windows (N = 298–299)',
      'ausgrid (excl. w7)': 'Ausgrid, excluding w7'}
M = ['C0', 'C1', 'C2', 'C2-raw', 'C3', 'C4', 'C4-cdf', 'C0+ACI', 'C2+ACI', 'C4+ACI', 'G']
WL = {7: '7', 14: '14', 28: '28', 0: 'exp.'}
out = []
P = lambda *s: out.append(' '.join(str(x) for x in s))


def f(x, d=3):
    return '' if pd.isna(x) else f'{x:.{d}f}'


# ---- verdict cells
P('### Verdict cells (PF1, asymmetric, 90 %)\n')
P('| Scope | W | best alternative (score) | C4 score ratio [95 % CI] | C4+ACI score ratio [95 % CI] | share ±5 pp: C4 / C4+ACI / best alt. | cell passes |')
P('|---|---|---|---|---|---|---|')
for sc in SC:
    for W in (7, 14):
        r = v[(v.scope == sc) & (v.pf == 'pf1') & (v.type == 'asym') & (v.level == 0.9) & (v.W == W)].iloc[0]
        ci = lambda A: b[(b.scope == sc) & (b.pf == 'pf1') & (b.type == 'asym') & (b.level == 0.9) & (b.W == W) &
                         (b.A == A) & (b.B == r.best_alt_score) & (b.metric == 'wink')].iloc[0]
        c4, c4a = ci('C4'), ci('C4+ACI')
        P(f'| {sc} | {W} | {r.best_alt_score} | {c4.ratio:.4f} [{c4.lo:.4f}, {c4.hi:.4f}] | '
          f'{c4a.ratio:.4f} [{c4a.lo:.4f}, {c4a.hi:.4f}] | {r.C4_share5:.3f} / {r["C4+ACI_share5"]:.3f} / '
          f'{r.best_alt_share5:.3f} | {"yes" if r["pass"] else "no"} |')
# ---- main tables
for sc in SC:
    P(f'\n**{TT[sc]}** — PF1, asymmetric scores, nominal 90 %\n')
    P('| Method | W | coverage | household cov. p10 | share ±2 pp | share ±5 pp | width | interval score | ratio vs C0 |')
    P('|---|---|---|---|---|---|---|---|---|')
    for W in (7, 14, 28, 0):
        for m in M:
            r = a[(a.scope == sc) & (a.pf == 'pf1') & (a.type == 'asym') & (a.level == 0.9) & (a.W == W) & (a.method == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            P(f'| {m} | {WL[W]} | {f(r.coverage)} | {f(r.hh_p10)} | {f(r.hh_within2)} | {f(r.hh_within5)} | '
              f'{f(r.width)} | {f(r.wink)} | {f(r.wink_vs_C0, 4)} |')
# ---- appendix 80 / 95
for lev in (0.8, 0.95):
    P(f'\n**Appendix — nominal {int(lev * 100)} %, PF1, asymmetric, W = 7 / 14** (coverage; share ±5 pp; ratio vs C0)\n')
    P('| Method | London W7 | London W14 | Ausgrid (8 w) W7 | Ausgrid (8 w) W14 | Ausgrid excl. w7 W7 | Ausgrid excl. w7 W14 |')
    P('|---|---|---|---|---|---|---|')
    for m in M:
        cells = []
        for sc in SC:
            for W in (7, 14):
                r = a[(a.scope == sc) & (a.pf == 'pf1') & (a.type == 'asym') & (a.level == lev) & (a.W == W) & (a.method == m)]
                cells.append('' if r.empty else f'{r.iloc[0].coverage:.3f}; {r.iloc[0].hh_within5:.2f}; {r.iloc[0].wink_vs_C0:.3f}')
        if any(cells):
            P(f'| {m} | ' + ' | '.join(cells) + ' |')
# ---- go/no-go rule in every secondary setting
P('\n**The preregistered rule applied to every setting** (cells passing out of 3 scopes; C4 / C4+ACI best score ratio '
  'vs the best alternative, range over scopes)\n')
P('| Point forecast | scores | level | W = 7 | W = 14 | W = 28 | expanding |')
P('|---|---|---|---|---|---|---|')
for pf in ('pf1', 'pf2'):
    for typ in ('asym', 'sym'):
        for lev in (0.8, 0.9, 0.95):
            cells = []
            for W in (7, 14, 28, 0):
                g = v[(v.pf == pf) & (v.type == typ) & (v.level == lev) & (v.W == W)]
                best = g[[c for c in ('C4_score_ratio', 'C4+ACI_score_ratio') if c in g]].min(1)
                cells.append(f'{int(g["pass"].sum())}/3 ({best.min():.3f}–{best.max():.3f})')
            P(f'| {"PF1 AdaptV" if pf == "pf1" else "PF2 gbmG"} | {typ} | {int(lev * 100)} % | ' + ' | '.join(cells) + ' |')
# ---- C2 share of gain
P('\n**Share of C4\'s interval-score gain over C0 achieved by C2 alone** (PF1, asymmetric, 90 %)\n')
P('| Scope | W = 7 | W = 14 | W = 28 | expanding |')
P('|---|---|---|---|---|')
for sc in SC:
    g = v[(v.scope == sc) & (v.pf == 'pf1') & (v.type == 'asym') & (v.level == 0.9)].set_index('W')
    P(f'| {sc} | ' + ' | '.join(f'{g.loc[W, "C2_share_of_gain"]:.2f} ({g.loc[W, "C4v"]})' for W in (7, 14, 28, 0)) + ' |')
# ---- coverage by window (W = 7)
P('\n**Marginal coverage and share of households within ±5 pp by window** (PF1, asymmetric, 90 %, W = 7)\n')
P('| Window | C0 | C2 | C3 | C4 | C4+ACI |')
P('|---|---|---|---|---|---|')
q = per[(per.pf == 'pf1') & (per.type == 'asym') & (per.level == 0.9) & (per.W == 7)]
for (ds, w), g in q.groupby(['dataset', 'window'], sort=False):
    g = g.set_index('method')
    P(f'| {ds} w{w} | ' + ' | '.join(f'{g.loc[m, "coverage"]:.3f} / {g.loc[m, "hh_within5"]:.2f}'
                                    for m in ('C0', 'C2', 'C3', 'C4', 'C4+ACI')) + ' |')
# ---- coverage by slot
P('\n**Coverage by 3-hour slot** (PF1, asymmetric, 90 %, W = 7; slot 0 = 00:00–03:00)\n')
P('| Scope | Method | ' + ' | '.join(f's{i}' for i in range(8)) + ' |')
P('|---|---|' + '---|' * 8)
for sc in SC:
    for m in ('C0', 'C2', 'C4', 'G'):
        r = a[(a.scope == sc) & (a.pf == 'pf1') & (a.type == 'asym') & (a.level == 0.9) & (a.W == 7) & (a.method == m)].iloc[0]
        P(f'| {sc} | {m} | ' + ' | '.join(f'{r[f"slot{i}_cov"]:.3f}' for i in range(8)) + ' |')
# ---- ACI-matched and other secondary bootstrap comparisons
P('\n**Secondary bootstrap comparisons** (PF1, asymmetric, 90 %; interval-score ratio [95 % CI])\n')
P('| Comparison | W | London | Ausgrid (8 w) | Ausgrid excl. w7 |')
P('|---|---|---|---|---|')
for A, B in (('C4+ACI', 'C0+ACI'), ('C4+ACI', 'C2+ACI'), ('C4+ACI', 'C4'), ('C4', 'G'), ('C4', 'C4-cdf')):
    for W in (7, 14):
        cells = []
        for sc in SC:
            r = b[(b.scope == sc) & (b.pf == 'pf1') & (b.type == 'asym') & (b.level == 0.9) & (b.W == W) & (b.A == A) &
                  (b.B == B) & (b.metric == 'wink')]
            cells.append('pending' if r.empty else f'{r.iloc[0].ratio:.4f} [{r.iloc[0].lo:.4f}, {r.iloc[0].hi:.4f}]')
        P(f'| {A} vs {B} | {W} | ' + ' | '.join(cells) + ' |')
open(f'{T}/report_fragments.md', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
