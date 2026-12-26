from orders import *
import model
from multiprocessing import Pool
import pandas as pd
from design import measure
def plans(r,b,n,extended=False):
    x,y,z,h=r.random((4,b,n)).argsort(-1)
    a=r.normal(size=(2,b,n));a-=a.mean(-1,keepdims=True)
    u,v=a;v-=u*(v*u).sum(1,keepdims=True)/(u*u).sum(1,keepdims=True)
    i,j=a.argsort(-1)
    def perm(base,p):return [base[:,row] for row in p]
    def rev(p):return [p,p[:,::-1]]
    def quartet(base):return perm(base,blocks(n))
    def half(base):return perm(base,rotations(n))
    # Every item visits all quarters, with fresh random within-quarter order.
    lat=[]
    for k in range(4):
        p=np.roll(x,n*k//4,axis=1).reshape(b,4,-1)
        lat.append(np.take_along_axis(p,r.random(p.shape).argsort(-1),2).reshape(b,n))
    out=dict(single=[x],rev2=rev(x),iid4=[x,y,z,h],latin4=lat,ortho4=rev(i)+rev(j),
             pairs4=rev(x)+rev(y),half4=half(x),block4=quartet(x),
             tree4=perm(x,design(n,4)),half8=half(x)+half(y),block8=quartet(x)+quartet(y))
    if extended:
        for k in [16,32]:
            extra=[x,y,z,h]+[r.random((b,n)).argsort(1) for _ in range(k//4-4)]
            for method,fn in [('block',quartet),('half',half)]:
                out[method+str(k)]=sum([fn(base) for base in extra],[])
    return out
def combine(pl,f):
    cache={}
    def score(p):
        key=p.tobytes()
        if key not in cache:cache[key]=f(p)
        return cache[key]
    return {k:np.mean([score(p) for p in v],axis=0) for k,v in pl.items()}
def task(args):
    name,seed=args
    large=seed>=51
    D,N,C=(48,128,16) if large else (24,64,8)
    model.D,model.N,model.C=D,N,C
    w=np.load(f'{name}{seed}.npy');K,G,_=model.params(w)
    out=[]
    for n in ([64,96,128] if large else [32,64]):
        r=np.random.default_rng(734500+seed*1000+n);b=250;I=np.arange(b)[:,None]
        for rep in range(20):
            i,y,q=model.sample(r,b,n);t=y[i==q[:,None]]
            def read(p):
                keys=i[I,p];vals=y[I,p];u=K[q].copy();a=np.empty((b,n))
                for step in range(n-1,-1,-1):
                    k=K[keys[:,step]];g=G[keys[:,step]]
                    a[:,step]=np.einsum('ij,ij->i',u,k)
                    if name=='delta':
                        a[:,step]*=g[:,0];u-=a[:,step,None]*k
                    else:u*=g
                return np.bincount((vals+I*C).ravel(),a.ravel(),minlength=b*C).reshape(b,C)
            if rep==0:np.testing.assert_allclose(read(np.tile(np.arange(n),(b,1))),model.run(w,(i,y,q)),atol=1e-11,rtol=0)
            a,z=[combine(plans(r,b,n,extended=n==128 and rep<8),read) for _ in range(2)]
            for m in a:out.append((name,D,seed,n,rep,m,*measure(a[m],z[m],t)))
    pd.DataFrame(out,columns='arch dim seed n batch method acc flip var'.split()).to_csv(f'raw/{name}{seed}.csv',index=False)
    print(name,seed,flush=True)
if __name__=='__main__':
    import os
    os.makedirs('raw',exist_ok=True)
    with Pool(5) as pool:pool.map(task,[('delta',s) for s in range(51,56)]+[(a,s) for a in ['delta','diag'] for s in range(5)])
