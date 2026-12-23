"""Checksum manifest of every reused input and every preserved earlier result (protocol: PRESERVE).
Run at the start (tag pre) and at the end (tag post); flv_manifest.py compare shows that nothing changed.
  python full_london_validation/scripts/flv_manifest.py pre|post|compare
-> full_london_validation/results/manifest_<tag>.csv  (path, role, bytes, mtime, sha256)
"""
import glob, hashlib, os, sys
import pandas as pd

FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(FLV)
NOV = os.path.dirname(HERE)
OLD = os.path.join(NOV, 'foundation_model_adaptive_combination_pilot')
IB = os.path.join(os.path.dirname(NOV), 'ibex_run')
SETS = {
    'reused: stage-1 oracle candidates (config B)': [f'{IB}/results/candidates/london_w*.npz'],
    'reused: stage-1 persistence candidates (config A)': [f'{HERE}/results/leak/candidates/london_w*.npz'],
    'reused: LightGBM quantiles (CQR base)': [f'{NOV}/results/moe_followup/cqr/london_w*.npz'],
    'reused: FM full-panel dev windows': [f'{OLD}/results/fm_raw/*_london_w[26]_all.npz'],
    'reused: N-HiTS 200-hh caches + G models': [f'{HERE}/results/candidates_nhits/london_w*_s*.npz',
                                                f'{HERE}/results/candidates_nhits/london_w*_s*/G_model.pt'],
    'preserved: 200-hh singles / pools': [f'{HERE}/results/cache_pools/singles_london_w*.npz',
                                          f'{HERE}/results/cache_pools/P*/london_w*.npz'],
    'preserved: 200-hh FM caches': [f'{HERE}/results/fm_raw/*_london_w*_pilot.npz'],
    'preserved: 200-hh calibration outputs': [f'{HERE}/results/raw/london_w*/*', f'{HERE}/results/fv/london_w*/*',
                                              f'{HERE}/results/summary/london_w*.csv'],
    'preserved: Ausgrid / SSEN outputs': [f'{HERE}/results/fv/ausgrid_w*/*', f'{HERE}/results/fv/ssen_w*/*',
                                          f'{HERE}/results/summary/ausgrid_w*.csv'],
    'preserved: final-validation tables / figures / reports': [f'{HERE}/final_validation/tables/*',
                                                               f'{HERE}/final_validation/figures/*.png',
                                                               f'{HERE}/final_validation/*.md',
                                                               f'{HERE}/final_validation/*.pdf'],
    'code: frozen method code': [f'{HERE}/hcal/*.py', f'{HERE}/scripts/run_cell.py',
                                 f'{HERE}/final_validation/scripts/*.py', f'{HERE}/final_validation/fvlib.py',
                                 f'{NOV}/conformal/pointfc.py', f'{NOV}/rpool/*.py', f'{OLD}/scripts/fm_infer.py',
                                 f'{OLD}/scripts/fm_run_task.py', f'{NOV}/scripts/run_task.py'],
}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def build(tag):
    rows = []
    for role, pats in SETS.items():
        for pat in pats:
            for p in sorted(glob.glob(pat)):
                if os.path.isfile(p):
                    st = os.stat(p)
                    rows.append(dict(role=role, path=os.path.relpath(p, os.path.dirname(NOV)), bytes=st.st_size,
                                     mtime=int(st.st_mtime), sha256=sha(p)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(FLV, 'results', f'manifest_{tag}.csv'), index=False)
    print(df.groupby('role').agg(n=('path', 'size'), gb=('bytes', lambda x: round(x.sum() / 1e9, 2))))


def compare():
    a = pd.read_csv(os.path.join(FLV, 'results', 'manifest_pre.csv'))
    b = pd.read_csv(os.path.join(FLV, 'results', 'manifest_post.csv'))
    m = a.merge(b, on='path', how='outer', suffixes=('_pre', '_post'), indicator=True)
    m['unchanged'] = m.sha256_pre == m.sha256_post
    out = m.groupby('role_pre').agg(files=('path', 'size'), unchanged=('unchanged', 'sum'))
    out.to_csv(os.path.join(FLV, 'results', 'manifest_compare.csv'))
    print(out); print('missing in post:', int((m._merge == 'left_only').sum()), 'new:', int((m._merge == 'right_only').sum()))


if __name__ == '__main__':
    compare() if sys.argv[1] == 'compare' else build(sys.argv[1])
