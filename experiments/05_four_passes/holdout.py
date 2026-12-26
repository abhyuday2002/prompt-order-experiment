"""Independent larger models. Fixed test at twice original dimensions and lengths."""
import model as M
from design import *
from pathlib import Path
import sys
def check(seed):
    M.D,M.N,M.C=48,128,16
    if '--train' in sys.argv:M.train(('delta',seed))
    w=np.load(f'delta{seed}.npy')
    r=np.random.default_rng(98700+seed)
    rows=[]
    for l in [64,96,128]:
        for step in range(20):
            n=250;i,y,q=M.sample(r,n,l);truth=y[i==q[:,None]];I=np.arange(n)[:,None]
            def calc():
                def f(j):
                    a=i[I,j];v=y[I,j];K,G,_=params(w);u=K[q].copy()
                    coef=np.empty((n,l))
                    for t in range(l-1,-1,-1):
                        k=K[a[:,t]]
                        coef[:,t]=np.einsum('ij,ij->i',u,k)*G[a[:,t],0]
                        u-=coef[:,t,None]*k
                    return np.bincount((v+16*I).ravel(),coef.ravel(),minlength=n*16).reshape(n,16)
                x,z=r.random((2,n,l)).argsort(2)
                if step==0:np.testing.assert_allclose(f(x),run(w,(i[I,x],y[I,x],q)),atol=1e-11)
                def pair(a):return (f(a)+f(a[:,::-1]))/2
                p=pair(x)
                return {'pairs4':(p+pair(z))/2,'half4':(p+pair(np.roll(x,l//2,axis=1)))/2,'rev2':p}
            a,b=calc(),calc()
            for m in a:rows.append((seed,l,m,*measure(a[m],b[m],truth)))
    return rows
if __name__=='__main__':
    with Pool(5) as pool:res=pool.map(check,range(51,56))
    d=pd.DataFrame(sum(res,[]),columns='seed length method accuracy disagree variance'.split())
    t=d.groupby(['seed','length','method']).mean()
    t.to_csv('holdout.csv')
    print(t.groupby(['length','method']).mean())
