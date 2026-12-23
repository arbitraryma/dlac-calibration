"""Tables from results/uq_raw/<tag>.pkl (fm_uq.py). EXPLORATORY.
  python scripts/fm_uq_summarize.py
-> results/tables/uq_main.csv (one row per cell x source x method x level x W), uq_identity.csv, uq_pinball.csv,
   uq_hh_cover.csv.gz, uq_cover_by_decile.csv
"""
import glob, os, pickle
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(HERE, 'results/tables')
SCAL = ['cover', 'miss_lo', 'miss_hi', 'width', 'wink', 'hh_within2', 'hh_within5', 'hh_cover_sd',
        'cover_top_yhat', 'cover_top_d', 'cover_top_d_common', 'width_top_yhat', 'width_top_d', 'width_top_d_common']


def main():
    rows, idr, pin, hh, dec = [], [], [], [], []
    for f in sorted(glob.glob(os.path.join(HERE, 'results/uq_raw/*.pkl'))):
        tag = os.path.basename(f)[:-4]
        ds, w = tag.split('_'); w = int(w[1:])
        r = pickle.load(open(f, 'rb'))
        for m, d in r['pinball'].items():
            for q, v in d.items():
                pin.append(dict(dataset=ds, window=w, model=m, level=q, pinball=v))
        blocks = [(('native', m), W, v['res'], v['diag']) for (m, W), v in r['native'].items()] + \
                 [(('combined', p), W, v['res'], v['diag']) for (p, W), v in r['combined'].items()]
        for (kind, src), W, res, diag in blocks:
            for (meth, lev), x in res.items():
                row = dict(dataset=ds, window=w, kind=kind, source=src, method=meth, level=lev, W=W)
                row.update({k: x.get('x_' + k, np.nan) for k in SCAL})
                rows.append(row)
                hh.append(pd.DataFrame(dict(dataset=ds, window=w, kind=kind, source=src, method=meth, level=lev, W=W,
                                            id=r['ids'], hh_cover=x['x_hh_cover'], hh_wink=x['x_hh_wink'])))
                for ax in ('ydec', 'ddec', 'ddec_common'):
                    for j, v in enumerate(x['x_cover_by_' + ax]):
                        dec.append(dict(dataset=ds, window=w, kind=kind, source=src, method=meth, level=lev, W=W,
                                        axis=ax, decile=j, cover=v))
                for s, v in enumerate(x['x_cover_by_slot']):
                    dec.append(dict(dataset=ds, window=w, kind=kind, source=src, method=meth, level=lev, W=W,
                                    axis='slot', decile=s, cover=v))
            for (meth, lev), dg in diag.items():
                for tail in ('lo', 'hi'):
                    t = dg.get(tail, {})
                    if 't1_identity_err' in t:
                        idr.append(dict(dataset=ds, window=w, kind=kind, source=src, base=meth, level=lev, W=W,
                                        tail=tail, eta=dg['eta'], identity_err_all=t['t1_identity_err'],
                                        identity_err_test=t['t1_identity_err_test'],
                                        bound_median=float(np.median(t['t1_bound'])),
                                        bound_max=float(np.max(t['t1_bound'])),
                                        dev_all_maxabs=float(np.abs(t['dev_all']).max()),
                                        dev_test_maxabs=float(np.abs(t['dev_test']).max())))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'uq_main.csv'), index=False)
    pd.DataFrame(idr).to_csv(os.path.join(TAB, 'uq_identity.csv'), index=False)
    pd.DataFrame(pin).to_csv(os.path.join(TAB, 'uq_pinball.csv'), index=False)
    pd.concat(hh).to_csv(os.path.join(TAB, 'uq_hh_cover.csv.gz'), index=False)
    pd.DataFrame(dec).to_csv(os.path.join(TAB, 'uq_cover_by_decile.csv'), index=False)
    print(pd.DataFrame(rows).query('level == 0.9 and W == 14')[['dataset', 'window', 'kind', 'source', 'method', 'cover',
                                                               'wink', 'hh_within5', 'cover_top_d']].to_string())


if __name__ == '__main__':
    main()
