"""Quick verification of the main effects and theory in the supplied files."""
import numpy as np
import pandas as pd
import model
from orders import blocks, cube, parity, rotations
from proof import check
from summarize import read

def check_operators():
    rng = np.random.default_rng(130)
    for n in (8, 32, 64, 96, 128):
        np.testing.assert_array_equal(np.sort(blocks(n),axis=0), np.sort(parity(n),axis=0))
        assert set(map(tuple,blocks(n)))==set(map(tuple,parity(n)))
        np.testing.assert_array_equal(blocks(n),cube(n)[[0,6,5,3]])
        assert set(map(tuple, rotations(n)))==set(map(tuple,cube(n)[[0,1,6,7]]))
    for h in range(3,6):
        n = 2**h
        k = rng.normal(size=(n,4))
        k /= np.linalg.norm(k,axis=1)[:,None]
        v = rng.normal(size=(n,3))
        # Polynomial arithmetic: the degree-r state takes a contribution
        # from degree r-1 on each write. Compare the exact coefficients.
        def series(order):
            s=np.zeros((h+2,4,3))
            for j in order:
                s[1:] -= (np.outer(k[j],k[j]) @ s[:-1])
                s[1] += np.outer(k[j],v[j])
            return s
        full=np.mean(list(map(series,cube(n,h))),axis=0)
        short=np.mean(list(map(series,parity(n,h))),axis=0)
        np.testing.assert_allclose(full[:h+1],short[:h+1],atol=1e-10,rtol=0)

def check_data():
    z=np.load('projections.npz')
    assert sum(len(z[d]) for d in z)==8075
    for d in z:
        assert z[d].shape[1:]==(8,96)
        np.testing.assert_allclose(np.linalg.norm(z[d],axis=2),1,atol=1e-6)
    for seed in range(5):
        assert np.load(f'language{seed}.npz')['W'].shape==(96,32)
    for name in ('delta','diag'):
        for seed in list(range(5))+(list(range(51,56)) if name=='delta' else []):
            w=np.load(f'{name}{seed}.npy')
            model.D,model.N,model.C=(48,128,16) if seed>=51 else (24,64,8)
            y=model.run(w,model.sample(np.random.default_rng(712),8,16))
            assert np.isfinite(y).all() and y.shape==(8,model.C)
    print('Projection and checkpoint checks passed.')

def check_results():
    d=read('raw').query('dim==48 and n==128')
    a=d.groupby(['seed','method'])[['acc','flip','var']].mean()
    b=read('neural').groupby(['seed','method'])[['acc','flip','var']].mean()
    for data,v,acc in [(a,31.65748266,.956),(b,13.72214031,.0146484375)]:
        x,y=[data.xs(i,level='method') for i in ('block4','half4')]
        observed=[100*(1-x['var']/y['var']).mean(),100*(x.acc-y.acc).mean()]
        np.testing.assert_allclose(observed,[v,acc],atol=1e-7)
        print(f'Variance reduction {observed[0]:.3f}% | accuracy gain {observed[1]:.4f} pp')
    z=read('source')
    for g,v in [(.5,.28269691),(1.,.19175337)]:
        p=z[z.gain==g].groupby(['language','method'])['var'].mean().unstack()
        np.testing.assert_allclose((1-p.block4/p.half4).mean(),v,atol=1e-7)
    s=pd.read_csv('spectra.csv').groupby('method').energy.mean()
    assert s[[f'mask{i}' for i in range(1,8)]].idxmin()=='mask7'
    s=read('terms').groupby('method').energy.mean()
    assert s[[f'mask{i}' for i in range(1,8)]].idxmin()=='mask7'
    r=pd.read_csv('reference.csv').groupby('method').mismatch.mean()
    assert abs(r.block4-.005684)<.000001
    print('Main tables and reference checks passed.')

if __name__=='__main__':
    check()
    check_operators()
    check_data()
    check_results()
