from compare import *
from pathlib import Path
def text_task(job):
    dom,shots=job
    data=np.load('projections.npz')[dom].astype(float)
    r=np.random.default_rng(805712+['inkscape','glib20','thunar','kio6'].index(dom)*100+shots)
    n=shots*8; b=10; I=np.arange(b)[:,None];R=32
    rows=[]
    for step in range(20):
        p=r.random((b,len(data))).argsort(1)
        keys=data[p[:,:shots]].reshape(b,n,-1)
        q=data[p[:,shots:shots+R]].reshape(b,R*8,-1);y=np.tile(np.eye(8),(b,shots,1))
        t=np.tile(np.arange(8),b*R); idx=np.tile(np.arange(8),(b,shots))
        def log(a,z,g,m):
            for j in range(b):
                rows.append((dom,shots,step*b+j,g,m,*measure(a[j],z[j],t[:8*R])))
        kn=keys.transpose(0,2,1);sim=q@kn
        for m,v in [('centroid',sim@y),('nearest',np.eye(8)[sim.argmax(-1)%8]),('ridge',q@np.linalg.solve(kn@keys+np.eye(96),kn@y))]:
            log(v,v,0,m)
        schedules=[plans(r,b,n) for _ in range(2)]
        for g in [.5,1.]:
            def f(orders):
                S=np.zeros((b,96,8))
                for j in orders.T:
                    k=keys[I[:,0],j];v=y[I[:,0],j]
                    S+=g*k[:,:,None]*(v-np.einsum('bi,bij->bj',k,S))[:,None,:]
                return S
            a,z=[combine(pl,f) for pl in schedules]
            for m in a:log(q@a[m],q@z[m],g,m)
    pd.DataFrame(rows,columns='domain shots episode gain method acc flip var'.split()).to_csv(f'text/{dom}{shots}.csv',index=False)
    print(dom,shots,flush=True)
if __name__=='__main__':
    Path('text').mkdir(exist_ok=True)
    with Pool(4) as pool:pool.map(text_task,[(d,s) for s in [4,8] for d in ['inkscape','glib20','thunar','kio6']])
