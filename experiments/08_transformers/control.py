"""Remove the relationship between messages and labels, preserving label counts."""
import transformer,split,numpy as np,pandas as pd
from multiprocessing import Pool
def run(pair):
    kind,i=pair
    model=split if kind=='split' else transformer
    w=dict(np.load(f'weights/{kind}{i}.npz'));data=np.load('projections.npz')
    results=[]
    for d,domain in enumerate(model.TEST):
        features=data[domain]
        for n in ([16,128] if model is split else [24,128]):
            rng=np.random.default_rng(7100000+30000*i+1000*d+n)
            N=2*n if model is split else n
            for j in range(4):
                x,y=model.episode(features,rng,4,n//8,queries=2)
                a=x.copy()
                section=slice(1,N,2) if model is split else slice(0,N)
                perm=rng.random((4,n)).argsort(1)
                a[:,section,96:104]=x[:,section,96:104][np.arange(4)[:,None],perm]
                def acc(z):return (model.forward(w,z,N,kind).argmax(-1)==y.argmax(-1)).mean()
                results.append((kind,i,domain,n,j,acc(x),acc(a)))
    return results
if __name__=='__main__':
    with Pool(5) as p: data=p.map(run,[(m,s) for m in ('causal','bias','set','split') for s in range(5)])
    df=pd.DataFrame(sum(data,[]),columns='model seed domain n batch intact shuffled'.split())
    df.to_csv('control.csv',index=False)
    print(df.groupby(['model','n'])[['intact','shuffled']].mean())
