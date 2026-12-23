"""rpool run_task (unchanged) via the FM pilot's fm_run_task wrapper (simplex supports up to M = 9), from this dir.
  python scripts/run_pool_task.py --config configs/P6.yaml --task 0
"""
import os, runpy, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = os.path.join(os.path.dirname(HERE), 'foundation_model_adaptive_combination_pilot')
runpy.run_path(os.path.join(OLD, 'scripts', 'fm_run_task.py'), run_name='__main__')
