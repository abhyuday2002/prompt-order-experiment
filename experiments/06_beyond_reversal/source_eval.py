"""Within each language, identify which of four software components a message came from."""
from compare import *
from pathlib import Path
def classify(lang):
    src=np.load('projections.npz')
    data=[src[d][:,lang,:].astype(float) for d in ['inkscape','glib20','thunar','kio6']]
    r=np.random.default_rng(70231+lang)
    n=64;b=20;R=64;t=np.repeat(np.arange(4),R);rows=[]
    for step in range(10):
        p=[r.random((b,len(a))).argsort(1) for a in data]
        keys=np.concatenate([a[j[:,:16]] for a,j in zip(data,p)],1)
        q=np.concatenate([a[j[:,16:16+R]] for a,j in zip(data,p)],1)
        y=np.tile(np.repeat(np.eye(4),16,axis=0),(b,1,1))
        # Fit episode-specific center to supports only
        mu=keys.mean(1,keepdims=True)
        keys-=mu;q-=mu
        keys/=np.maximum(1e-12,np.linalg.norm(keys,axis=2,keepdims=True))
        q/=np.maximum(1e-12,np.linalg.norm(q,axis=2,keepdims=True))
        def log(m,a,z,g):
            for j in range(b):rows.append((lang,step*b+j,g,m,*measure(a[j],z[j],t)))
        kn=keys.transpose(0,2,1);sim=q@kn
        for m,v in [('centroid',sim@y),('nearest',np.eye(4)[sim.argmax(-1)//16]),('ridge',q@np.linalg.solve(kn@keys+np.eye(96),kn@y))]:
            log(m,v,v,0)
        schedules=[plans(r,b,n) for _ in range(2)]
        for g in [.5,1.]:
            def f(orders):
                S=np.zeros((b,96,4))
                for j in orders.T:
                    k=keys[np.arange(b),j];v=y[np.arange(b),j]
                    S+=g*k[:,:,None]*(v-np.einsum('bi,bij->bj',k,S))[:,None,:]
                return S
            a,z=[combine(pl,f) for pl in schedules]
            for m in a:log(m,q@a[m],q@z[m],g)
    pd.DataFrame(rows,columns='language episode gain method acc flip var'.split()).to_csv(f'source/{lang}.csv',index=False)
if __name__=='__main__':
    Path('source').mkdir(exist_ok=True)
    with Pool(4) as pool:pool.map(classify,range(8))
