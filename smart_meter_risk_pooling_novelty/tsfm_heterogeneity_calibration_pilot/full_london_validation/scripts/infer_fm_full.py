"""Full-population zero-shot FM inference for the full-London validation (protocol §4).

Runs ../../foundation_model_adaptive_combination_pilot/scripts/fm_infer.py UNCHANGED with --hh all (all live London
households of the window, same checkpoints/revisions, 84-day context, 56 origins); only the output root is redirected
to full_london_validation/ so no earlier result directory is written.
  python full_london_validation/scripts/infer_fm_full.py --model chronos2 --dataset london --window 0
-> full_london_validation/results/fm_raw/<model>_london_w<k>_all.npz (+ _info.json)
"""
import os, sys
FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = os.path.join(os.path.dirname(os.path.dirname(FLV)), 'foundation_model_adaptive_combination_pilot')
sys.path.insert(0, os.path.join(OLD, 'scripts'))
import fm_infer as F  # noqa: E402

F.HERE = FLV
if __name__ == '__main__':
    if '--hh' not in sys.argv:
        sys.argv += ['--hh', 'all']
    F.main()
