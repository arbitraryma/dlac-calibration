"""Frozen two-way-global (a, b) choice and per-day SSE of every (dataset, window, V) from the confirmatory run
-> results/conformal/tw_global_choices.npz (keys <ds>_w<k>_V<V>|ab, |sse_d). Same code as used for pilot 01."""
import os
import numpy as np

out = {}
for ds in ('london', 'ausgrid'):
    for w in range(8):
        for V in (3, 7, 14, 28):
            f = np.load(f'results/confirm/{ds}_w{w}/V{V}/fam_tw__global__cur.npz')
            c = f['glob|choice']
            assert (c == c.flat[0]).all()
            out[f'{ds}_w{w}_V{V}|ab'] = np.array(eval(str(f['grid'][int(c.flat[0])])))
            out[f'{ds}_w{w}_V{V}|sse_d'] = f['glob|sse_d']
os.makedirs('results/conformal', exist_ok=True)
np.savez_compressed('results/conformal/tw_global_choices.npz', **out)
print('ok', len(out))
