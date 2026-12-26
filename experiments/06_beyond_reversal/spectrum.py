"""Fresh queries including a noisy condition. Estimate switch energies and compare replicated and deeper designs."""
from compare import *
def study(seed):
    model.D,model.N,model.C=48,128,16
    w=np.load(f'delta{seed}.npy');K,G,_=model.params(w);b=200;I=np.arange(b)[:,None];n=128
    r=np.random.default_rng(601301+seed);rows=[]
    for step in range(10):
        i=r.random((b,n)).argsort(1);v=r.integers(16,size=(b,n));q=K[i[:,0]]
        z=r.normal(size=q.shape);z-=q*(q*z).sum(1,keepdims=True)
        u0=np.stack([q,.8*q+.6*z/np.linalg.norm(z,axis=1,keepdims=True)],axis=1)
        def f(ord):
            ids=i[I,ord];vals=v[I,ord];u=u0.copy();a=np.empty((b,2,n))
            for t in reversed(range(n)):
                k=K[ids[:,t]];a[:,:,t]=np.einsum('bjd,bd->bj',u,k)*G[ids[:,t],0,None]
                u-=a[:,:,t,None]*k[:,None,:]
            return np.bincount((vals[:,None,:]+16*np.arange(2*b).reshape(b,2,1)).ravel(),a.ravel(),minlength=b*32).reshape(b,2,16)
        if step==0:np.testing.assert_allclose(f(np.tile(np.arange(n),(b,1)))[:,0],model.run(w,(i,v,i[:,0])),atol=1e-11,rtol=0)
        def calc():
            x,y=r.random((2,b,n)).argsort(2)
            d={}
            for h in [3,4,5,6]:
                d[f'p{2**(h-1)}']=[x[:,j] for j in parity(n,h)]
            full=[x[:,j] for j in cube(n)]
            for m in range(1,8):d['mask'+str(m)]=[v for j,v in enumerate(full) if (j&m).bit_count()%2==0]
            d['full']=full
            d['rep8']=d['p4']+[y[:,j] for j in blocks(n)]
            return combine(d,f)
        a,z=calc(),calc()
        for m in a:
            for j in range(2):
                err=a[m][:,j]-a['full'][:,j];err-=err.mean(1,keepdims=True)
                rows.append((seed,step,[1,.8][j],m,(err**2).sum(1).mean(),*measure(a[m][:,j],z[m][:,j],v[:,0])))
    print(seed,flush=True);return rows
if __name__=='__main__':
    with Pool(5) as pool:res=pool.map(study,range(51,56))
    d=pd.DataFrame(sum(res,[]),columns='seed batch cosine method energy acc flip var'.split())
    d.to_csv('spectra.csv',index=False)
    print(d.groupby(['cosine','method'])[['energy','acc','flip','var']].mean().round(6).to_string())
