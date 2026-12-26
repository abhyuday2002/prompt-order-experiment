"""Re-evaluate frozen weights at several fixed bias multipliers on paired new draws."""
import numpy as np,pandas as pd,transformer as tr,split
from orders import cube
from multiprocessing import Pool
from bench import tiled
from functools import lru_cache
from pathlib import Path
import sys,time
raw=tr.mask
@lru_cache(maxsize=8)
def rescale(n,t,alpha):
    default=raw(n,t,'bias')
    return np.where(default < -1e7,default,default*float(alpha)).astype('f')
def test(job):
    mode,seed=job
    start=time.perf_counter()
    w=dict(np.load(f'weights/{mode}{seed}.npz'))
    data=np.load('projections.npz');rows=[]
    big=mode=='split'
    if big: n,b,steps,queries=512,1,3,4
    else:n,b,steps,queries=128,8,4,2
    if not big:tr.mask=rescale
    for d,domain in enumerate(tr.TEST):
        r=np.random.default_rng(190000+4000*seed+500*d+n)
        feats=data[domain];I=np.arange(b)[:,None]
        for step in range(steps):
            x,y=(split if big else tr).episode(feats,r,b,n//8,queries=queries,shuffle=False)
            p=r.random((2,b,n)).argsort(-1)
            truth=y.argmax(-1)
            for alpha in ([1] if big else [0,.0625,.25,1,4]):
                def logits(o):
                    z=x.copy()
                    if big:
                        z[:,:2*n:2]=x[I,2*o];z[:,1:2*n:2]=x[I,2*o+1]
                        return tiled(w,z,2*n)
                    z[:,:n]=x[I,o]
                    return tr.forward(w,z,n,alpha)
                orbit=np.array([[logits(u[:,q]) for q in cube(n)] for u in p],dtype=float)
                mean=orbit.mean(1)
                def norm2(v):return ((v-v.mean(-1,keepdims=True))**2).sum(-1)
                between=norm2(mean[0]-mean[1]).mean(-1)/2
                for k,ix in dict(half=[0,1,6,7],parity=[0,3,5,6],one=[0],all8=range(8)).items():
                    out=orbit[:,ix].mean(1)
                    a=out.argmax(-1)
                    acc=(a==truth).mean((0,2));flip=(a[0]!=a[1]).mean(-1)
                    within=norm2(out-mean).mean((0,2))
                    direct=norm2(out[0]-out[1]).mean(-1)/2
                    for j in range(b):
                        rows.append((mode,seed,n,domain,step*b+j,alpha,k,acc[j],flip[j],within[j],between[j],direct[j],between[j]+within[j]))
    frame=pd.DataFrame(rows,columns='model seed n domain episode alpha method accuracy flip within between direct total'.split())
    frame.to_csv('intervention/'+mode+str(seed)+'.csv',index=False)
    print(mode,seed,time.perf_counter()-start,flush=True)
if __name__=='__main__':
    Path('intervention').mkdir(exist_ok=True)
    with Pool(5) as p:p.map(test,[(m,s) for m in sys.argv[1:] for s in range(5)],chunksize=1)
