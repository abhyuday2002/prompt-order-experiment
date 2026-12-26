"""Quick checks on shipped outputs, no training required."""
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import model
from design import score
from diagnostics import exact
from four_pass import half_turn_orders

exact()
subprocess.run([sys.executable, 'exact.py'], check=True)
rng = np.random.default_rng(4)
for n in range(3, 25):
    orders = half_turn_orders(n, rng)
    ranks = orders.argsort(1)
    assert np.all((ranks[:, :, None] < ranks[:, None, :]).sum(0) == 2*(1-np.eye(n)))
for path in sorted(Path('.').glob('*.npy')):
    w = np.load(path)
    model.D, model.N, model.C = (24,64,8) if len(w)==64 else (48,128,16)
    inputs = model.sample(rng, 12, 17)
    observed = model.run(w, inputs)
    if len(w)==64:
        np.testing.assert_allclose(observed, score(w,*inputs), atol=1e-11)
    else:
        assert observed.shape == (12,16) and np.isfinite(observed).all()
assert len(list(Path('.').glob('*.npy'))) == 15
assert len(pd.read_csv('learned.csv')) == 8000
assert len(pd.read_csv('digits.csv')) == 23000
h = pd.read_csv('holdout.csv').query('length==128').set_index(['seed','method'])
a, b = [h.xs(m,level='method') for m in ['half4','pairs4']]
v = 100*(1-a.variance/b.variance)
gain = 100*(a.accuracy-b.accuracy)
assert (v>0).all() and (gain>0).all()
np.testing.assert_allclose([a.accuracy.mean(), b.accuracy.mean(), a.disagree.mean(), b.disagree.mean()],
                           [.84912,.83066,.12680,.17416])
for title,s in [('Accuracy gain, pp',gain),('Variance reduction, %',v)]:
    print(title, round(s.mean(),4), '+/-', round(s.sem()*2.776445,4))
print('All checks passed.')
