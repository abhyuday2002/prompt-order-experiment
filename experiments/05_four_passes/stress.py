"""Untrained continuous random keys. Matched queries and orders across all gains."""
from design import *
def trial(seed):
    r=np.random.default_rng(530031+seed);d=24;l=48;n=250;I=np.arange(n)[:,None]
    unit=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
    rows=[]
    for _ in range(12):
        keys=unit(r.normal(size=(n,l,d)))
        y=r.integers(8,size=(n,l));t=y[:,0]
        noise=r.normal(size=(n,d));base=keys[:,0]
        q=np.stack([base,.8*base+.6*unit(noise-(base*noise).sum(1,keepdims=True)*base)],1)
        gains=np.array([.25,.5,.9,1.3,1.7])
        ranks=r.normal(size=(2,2,n,l));ranks-=ranks.mean(-1,keepdims=True)
        def calc(a,b):
            h=unit(a);z=b-(b*h).sum(1,keepdims=True)*h
            x=a.argsort(1);v=b.argsort(1);orth=z.argsort(1)
            def f(j):
                u=np.broadcast_to(q,(len(gains),n,2,d)).copy()
                out=np.zeros((len(gains),n,2,8))
                for s in j.T[::-1]:
                    k=keys[np.arange(n),s]
                    c=np.einsum('gnqd,nd->gnq',u,k)*gains[:,None,None]
                    u-=c[...,None]*k[None,:,None,:]
                    out+=c[...,None]*np.eye(8)[y[np.arange(n),s]][None,:,None,:]
                return out
            def pair(j):return (f(j)+f(j[:,::-1]))/2
            p=pair(x)
            return {'pairs4':(p+pair(v))/2,'half4':(p+pair(np.roll(x,l//2,axis=1)))/2,
                    'orth4':(p+pair(orth))/2}
        a,b=[calc(*v) for v in ranks]
        for g,gain in enumerate(gains):
            for j,cos in enumerate([1,.8]):
                for meth in a:rows.append((seed,gain,cos,meth,*measure(a[meth][g,:,j],b[meth][g,:,j],t)))
    return rows
if __name__=='__main__':
    with Pool(5) as pool:res=pool.map(trial,range(5))
    d=pd.DataFrame(sum(res,[]),columns='seed gain cosine method accuracy disagree variance'.split())
    t=d.groupby(['seed','gain','cosine','method']).mean()
    t.to_csv('stress.csv')
    print(t.groupby(['gain','cosine','method']).mean().unstack(-1).round(6).to_string())
