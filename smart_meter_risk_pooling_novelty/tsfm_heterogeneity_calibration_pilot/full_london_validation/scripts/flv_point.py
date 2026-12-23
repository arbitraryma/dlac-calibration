"""Point accuracy and AdaptV comparisons on the full population (protocol §5): the FM pilot's fm_summarize.py,
UNCHANGED, with its module paths pointed at this study's caches and rpool outputs and CELLS = the 6 confirmatory
London windows. Config A reuses config B's P3 (FM only; temperature-free).
  FLV_MODE=A python full_london_validation/scripts/flv_point.py -> results/cfg<mode>/point/{methods_by_window.csv, ...}
"""
import os, sys
FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOV = os.path.dirname(os.path.dirname(FLV))
OLD = os.path.join(NOV, 'foundation_model_adaptive_combination_pilot')
mode = os.environ.get('FLV_MODE', 'A')
root = os.path.join(FLV, 'results', f'cfg{mode}')
if mode == 'A':
    for sub in ('eval_pools', 'cache_pools'):
        dst = os.path.join(root, sub, 'P3')
        if not os.path.lexists(dst):
            os.symlink(os.path.join(FLV, 'results', 'cfgB', sub, 'P3'), dst)
sys.path.insert(0, os.path.join(OLD, 'scripts'))
import fm_summarize as FS  # noqa: E402
FS.EVAL = os.path.join(root, 'eval_pools')
FS.CACHE = os.path.join(root, 'cache_pools')
FS.TAB = os.path.join(root, 'point')
FS.DIAG = os.path.join(root, 'point', 'diag_raw')
FS.CELLS = {'london': [int(x) for x in os.environ.get('FLV_WINDOWS', '0 1 3 4 5 7').split()]}
FS.main()
