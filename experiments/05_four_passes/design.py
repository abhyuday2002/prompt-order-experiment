"""All design comparisons operate on the same set, query and independent random base orders."""
import numpy as np
import pandas as pd
from model import params,sample,run
from multiprocessing import Pool
def score(w,i,y,q):
    K,G,_=params(w);u=K[q].copy();b,l=i.shape
    a=np.zeros((b,l))
    for t in reversed(range(l)):
        j=i[:,t];k=K[j];g=G[j]
        a[:,t]=(u*k).sum(1)
        if g.shape[1]==1:
            a[:,t]*=g[:,0];u-=a[:,t,None]*k
        else:u*=g
    return np.bincount((y+8*np.arange(b)[:,None]).ravel(),a.ravel(),minlength=b*8).reshape(b,8)
def schemes(f,idx):
    x,y,z,h=idx[:4]
    def pair(a):return (f(a)+f(a[:,::-1]))*.5
    a=f(x);b=f(y);p=(a+f(x[:,::-1]))*.5;r=(b+f(y[:,::-1]))*.5
    j=np.roll(x,x.shape[1]//2,axis=1)
    m=pair(j)
    out={'single':a,'iid2':(a+b)/2,'rev2':p,'iid4':(a+b+f(z)+f(h))/4,'pairs4':(p+r)/2,
         'half4':(p+m)/2,'cyclic4':sum(f(np.roll(x,t*x.shape[1]//4,axis=1)) for t in range(4))/4,
         'pairs8':(p+r+pair(z)+pair(h))/4,
         'half8':(p+m+r+pair(np.roll(y,y.shape[1]//2,axis=1)))/4,
         'quarters8':(p+m+pair(np.roll(x,x.shape[1]//4,axis=1))+pair(np.roll(x,-x.shape[1]//4,axis=1)))/4}
    return out
def measure(a,b,t):
    ans=a.argmax(1);ans2=b.argmax(1)
    dif=a-b;dif-=dif.mean(1,keepdims=True)
    return ((ans==t).mean()+(ans2==t).mean())/2,(ans!=ans2).mean(),.5*(dif**2).sum(1).mean()
def learned(job):
    name,seed=job;w=np.load(f'{name}{seed}.npy');rows=[]
    for l in [20,32,48,64]:
        r=np.random.default_rng(192000+seed*100+l)
        for batch in range(20):
            n=500;i,y,q=sample(r,n,l);t=y[i==q[:,None]];I=np.arange(n)[:,None]
            if not batch:np.testing.assert_allclose(score(w,i,y,q),run(w,(i,y,q)),atol=1e-11)
            def calc():
                cache={}
                def f(order):
                    key=order.tobytes()
                    if key not in cache:cache[key]=score(w,i[I,order],y[I,order],q)
                    return cache[key]
                return schemes(f,r.random((4,n,l)).argsort(-1))
            a,b=calc(),calc()
            for method in a:
                rows.append((name,seed,l,batch,method,*measure(a[method],b[method],t)))
    print(job,flush=True);return rows
if __name__=='__main__':
    with Pool(5) as pool:res=pool.map(learned,[(n,s) for n in ['delta','diag'] for s in range(5)])
    d=pd.DataFrame(sum(res,[]),columns='model seed length batch method accuracy disagree variance'.split())
    d.to_csv('learned.csv',index=False)
