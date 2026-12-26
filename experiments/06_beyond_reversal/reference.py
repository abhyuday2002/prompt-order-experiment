"""Agreement with an independent 256-pass approximation on new support sets."""
from compare import *
def trial(seed):
    par=np.load(f'language{seed}.npz')
    src=np.load('projections.npz');rows=[];b=10;R=32;n=64;I=np.arange(b)[:,None];truth=np.tile(np.arange(8),R)
    for dom in ['inkscape','glib20','thunar','kio6']:
        data=src[dom].astype(float)@par['W'];data/=np.linalg.norm(data,axis=2,keepdims=True)
        r=np.random.default_rng(1975123+seed*500+len(data))
        for t in range(3):
            j=r.random((b,len(data))).argsort(1)
            keys=data[j[:,:8]].reshape(b,n,32)
            q=data[j[:,8:8+R]].reshape(b,R*8,32)
            y=np.tile(np.eye(8),(b,8,1))
            def f(order):
                S=np.zeros((b,32,8))
                for a in order.T:
                    k=keys[I[:,0],a];v=y[I[:,0],a]
                    S+=float(par['gate'])*k[:,:,None]*(v-np.einsum('bi,bij->bj',k,S))[:,None,:]
                return S
            def ref128():
                # 16 independent full 8-element orbits
                return sum(f(p[:,o]) for p in r.random((16,b,n)).argsort(2) for o in cube(n))/128
            lo,hi=q@ref128(),q@ref128();target=(lo+hi)/2
            p=plans(r,b,n);base=keys[:,:,0].argsort(1)
            p['sorted']=[base];p['sorted4']=[base[:,s] for s in blocks(n)]
            z={name:q@v for name,v in combine(p,f).items()}
            z['centroid']=q@keys.transpose(0,2,1)@y
            z['ridge']=q@np.linalg.solve(keys.transpose(0,2,1)@keys+np.eye(32),keys.transpose(0,2,1)@y)
            z['halfref']=lo;z['target']=target
            for m,out in z.items():
                err=out-target;err-=err.mean(2,keepdims=True)
                rows.append((seed,dom,t,m,(err**2).sum(2).mean(),(out.argmax(2)!=target.argmax(2)).mean(),(out.argmax(2)==truth).mean()))
    return rows
if __name__=='__main__':
    with Pool(5) as pool:res=pool.map(trial,range(5))
    d=pd.DataFrame(sum(res,[]),columns='seed domain batch method mse mismatch acc'.split())
    d.to_csv('reference.csv',index=False)
    print(d.groupby('method')[['mse','mismatch','acc']].mean().round(7))
