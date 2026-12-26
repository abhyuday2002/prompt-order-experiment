"""Post-hoc replication with 32 independent base orders per support set, direct sample variance."""
import numpy as np,pandas as pd,transformer as tr
from orders import cube
from multiprocessing import Pool
from scipy.stats import t as student
from pathlib import Path
import time,sys
def run(seed):
    start=time.perf_counter()
    data=np.load('projections.npz');rows=[];n=128;b=8;K=32
    I=np.arange(b)[:,None]
    weights={m:dict(np.load(f'weights/{m}{seed}.npz')) for m in ['causal','bias']}
    for d,domain in enumerate(tr.TEST):
        r=np.random.default_rng(530000+100*seed+d);feats=data[domain]
        for step in range(2):
            x,y=tr.episode(feats,r,b,n//8,queries=2,shuffle=False)
            p=r.random((K,b,n)).argsort(-1)
            for mode,w in weights.items():
                for alpha in [0,1]:
                    def f(o):
                        z=x.copy();z[:,:n]=x[I,o]
                        return tr.forward(w,z,n,'bias' if alpha else 'causal')
                    orbit=np.array([[f(u[:,q]) for q in cube(n)] for u in p],dtype=float)
                    for k,ix in dict(half=[0,1,6,7],parity=[0,3,5,6],one=[0],all8=range(8)).items():
                        out=orbit[:,ix].mean(1)
                        pred=out.argmax(-1)
                        count=np.eye(8)[pred].sum(0)
                        flip=(1-(count*(count-1)).sum(-1)/(K*(K-1))).mean(-1)
                        acc=(pred==y.argmax(-1)).mean((0,2))
                        var=(out-out.mean(-1,keepdims=True)).var(0,ddof=1).sum(-1).mean(-1)
                        for j in range(b):rows.append((mode,seed,domain,step*b+j,alpha,k,var[j],acc[j],flip[j]))
    pd.DataFrame(rows,columns='model seed domain episode alpha method variance accuracy flip'.split()).to_csv(f'repeat/seed{seed}.csv',index=False)
    print(seed,time.perf_counter()-start,flush=True)
def summary():
    df=pd.concat([pd.read_csv(f) for f in sorted(Path('repeat').glob('seed*.csv'))])
    assert len(df)==5120
    a=df.groupby(['model','alpha','method','seed'])[['variance','accuracy','flip']].mean()
    a.to_csv('replication_seeds.csv')
    out=[]
    for m in ['causal','bias']:
        x=a.loc[m].unstack([0,1])
        def add(metric,v):
            d=student.ppf(.975,4)*v.std()/np.sqrt(5)
            out.append((m,metric,v.mean(),v.mean()-d,v.mean()+d,(v>0).sum(),*v.values))
        def drop(alpha):return 100*(1-x.variance[alpha,'parity']/x.variance[alpha,'half'])
        for j in [0,1]:
            add(f'reduction_{j}',drop(j))
            add(f'acc_gain_pp_{j}',100*(x.accuracy[j,'parity']-x.accuracy[j,'half']))
            add(f'flip_drop_pp_{j}',100*(x.flip[j,'half']-x.flip[j,'parity']))
        add('interaction_pp',drop(0)-drop(1))
    d=pd.DataFrame(out,columns='model metric mean lo hi positive seed0 seed1 seed2 seed3 seed4'.split())
    print(d.round(4).to_string(index=False));d.to_csv('replication.csv',index=False)
if __name__=='__main__':
    if '--run' in sys.argv:
        Path('repeat').mkdir(exist_ok=True)
        with Pool(5) as p:p.map(run,range(5))
    summary()
