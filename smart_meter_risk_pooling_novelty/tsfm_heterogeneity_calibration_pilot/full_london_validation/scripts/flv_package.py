"""Build the three full-London zips (manuscript package, all PDF figures, revised Overleaf project).
  python3 full_london_validation/scripts/flv_package.py
Each zip contains SHA256SUMS.txt for its own files. Large per-household files are excluded."""
import glob
import hashlib
import io
import os
import zipfile

FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FV = os.path.join(os.path.dirname(FLV), 'final_validation')
SKIP_EXT = ('.npz', '.pkl', '.gz', '.aux', '.log', '.bbl', '.blg', '.fls', '.fdb_latexmk', '.out', '.synctex.gz')


def build(name, items):
    """items: list of (absolute source path, archive path)."""
    out = os.path.join(FLV, name)
    sums = []
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for src, arc in sorted(set(items), key=lambda t: t[1]):
            if src.endswith(SKIP_EXT) or '/.' in arc or os.path.basename(arc).startswith('.'):
                continue
            data = open(src, 'rb').read()
            z.writestr(arc, data)
            sums.append(f'{hashlib.sha256(data).hexdigest()}  {arc}')
        z.writestr('SHA256SUMS.txt', '\n'.join(sums) + '\n')
    print(f'{name}: {len(sums)} files, {os.path.getsize(out) / 1e6:.1f} MB')


def tree(root, prefix, pattern='**/*'):
    return [(p, os.path.join(prefix, os.path.relpath(p, root))) for p in glob.glob(os.path.join(root, pattern),
            recursive=True) if os.path.isfile(p)]


DOCS = ['FULL_LONDON_FINAL_REPORT.md', 'FULL_LONDON_FINAL_REPORT.pdf', 'EXECUTIVE_SUMMARY.md',
        'FULL_LONDON_VALIDATION_PROTOCOL.md', 'CACHE_REUSE_AUDIT.md', 'IMPLEMENTATION_EQUIVALENCE_AUDIT.md',
        'EXPERIMENT_COMPLETION_STATUS.md', 'STATISTICAL_INFERENCE_AUDIT.md', 'DATA_LEAKAGE_AUDIT.md',
        'COMPUTATIONAL_SCALABILITY_REPORT.md', 'METHOD_COMPONENT_DECISIONS.md', 'PUBLICATION_READINESS.md',
        'REPRODUCIBILITY.md']

# 1. manuscript package
items = [(os.path.join(FLV, d), f'reports/{d}') for d in DOCS]
items += tree(os.path.join(FLV, 'tables'), 'tables')
items += tree(os.path.join(FLV, 'figures'), 'figures', '*.pdf')
items += tree(os.path.join(FLV, 'figures', 'data'), 'figures/data')
items += [(os.path.join(FV, 'FINAL_METHODS.md'), 'method_dictionaries/FINAL_METHODS.md'),  # 200-hh study, unchanged
          (os.path.join(FV, 'manuscript', 'ID_DICTIONARY.md'), 'method_dictionaries/ID_DICTIONARY.md')]
items += [(p, f'results/{os.path.relpath(p, os.path.join(FLV, "results"))}')
          for p in glob.glob(os.path.join(FLV, 'results', '*', 'tables', '*.csv'))
          + glob.glob(os.path.join(FLV, 'results', '*', 'point', '*.csv'))
          + glob.glob(os.path.join(FLV, 'results', 'tables', '*.csv'))
          + glob.glob(os.path.join(FLV, 'results', 'manifest_*.csv'))]
items += tree(os.path.join(FLV, 'scripts'), 'reproducibility/scripts', '*.py')
items += tree(os.path.join(FLV, 'slurm'), 'reproducibility/slurm')
items += tree(os.path.join(FLV, 'configs'), 'reproducibility/configs')
build('FULL_LONDON_MANUSCRIPT_PACKAGE.zip', items)

# 2. all PDF figures (report figures + manuscript figures)
items = tree(os.path.join(FLV, 'figures'), 'report_figures', '*.pdf')
items += tree(os.path.join(FLV, 'manuscript', 'overleaf', 'figures'), 'manuscript_figures', '*.pdf')
build('FULL_LONDON_ALL_PDF_FIGURES.zip', items)

# 3. revised Overleaf project (sources only; no build products)
items = tree(os.path.join(FLV, 'manuscript', 'overleaf'), 'overleaf')
items = [(s, a) for s, a in items if not (a.endswith('.pdf') and a.count('/') == 1)]  # drop compiled main/supplement
build('APPLIED_ENERGY_OVERLEAF_FULL_LONDON_READY.zip', items)
