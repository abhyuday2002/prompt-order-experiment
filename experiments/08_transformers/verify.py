"""Fast checks on outputs, checkpoints, order algebra and implementation."""
import pandas as pd,numpy as np,orders,transformer,split
from pathlib import Path
from bench import tiled
for size in [8,16,24,32,64,128,512]:
    c=orders.cube(size)
    assert {tuple(x) for x in c[[0,3,5,6]]}=={tuple(x) for x in orders.blocks(size)}
    assert {tuple(x) for x in c[[0,1,6,7]]}=={tuple(x) for x in orders.rotations(size)}
    for i in range(8):
        assert np.array_equal(c[:,c[i]],c[np.arange(8)^i])
transformer.verify();split.verify()
r=np.random.default_rng(94766)
for model in ['set','causal','bias','split']:
    big=model=='split'
    for i in range(5):
        w=dict(np.load('weights/'+model+str(i)+'.npz'))
        assert sum(x.size for x in w.values())==(1194112 if big else 105536)
        assert all(np.isfinite(v).all() for v in w.values())
        df=pd.read_csv('results/'+model+str(i)+'.csv')
        assert len(df)==(320 if big else 512)*12
        assert (df['mode']==model).all() and (df.seed==i).all()
        if model=='set':
            assert df.disagreement.max()==0 and df.variance.max()<1e-10
        if big:
            x,y=split.episode(np.load('projections.npz')['thunar'],r,2,16,queries=2)
            a=tiled(w,x,256);b=split.forward(w,x,256,'split')
            np.testing.assert_allclose(a,b,atol=3e-4,rtol=1e-4)
            assert (a.argmax(-1)==b.argmax(-1)).all()
f=pd.read_csv('control.csv')
assert len(f)==640
assert (f.groupby(['model','n']).shuffled.mean().between(.09,.16)).all()
assert np.loadtxt('gpt.txt',dtype=str).shape==(8,32)
assert len(pd.read_csv('intervention_summary.csv'))==11
assert len(pd.read_csv('intervention_seeds.csv'))==220
assert int(pd.read_csv('longest.csv').positions.iloc[0])==24824
assert int(pd.read_csv('bench.csv').top1_same.sum())==48
print('Checkpoint, data, order and numerical checks passed.')
assert len(pd.read_csv('replication.csv'))==14
rep=pd.concat([pd.read_csv(f) for f in sorted(Path('repeat').glob('seed*.csv'))])
assert len(rep)==5120 and (rep.variance>=0).all()
for k in ['causal','bias']:
    a=rep[rep.model==k].groupby(['seed','method','alpha']).variance.mean().unstack([1,2])
    r=pd.read_csv('replication.csv').set_index(['model','metric'])
    gains=[100*(1-a['parity',i]/a['half',i]) for i in [0,1]]
    np.testing.assert_allclose((gains[0]-gains[1]).mean(),r.loc[(k,'interaction_pp'),'mean'])
print('Replication table verified.')
