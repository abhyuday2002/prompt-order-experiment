from compare import *
from pathlib import Path
def task_text(seed):
    W=np.load(f'language{seed}.npz');gate=float(W['gate']);src=np.load('projections.npz')
    rows=[]
    for k,dom in enumerate(['inkscape','glib20','thunar','kio6']):
        data=src[dom].astype(float)@W['W'];data/=np.linalg.norm(data,axis=2,keepdims=True)
        r=np.random.default_rng(351700+seed*100+k)
        n=64;b=20;R=32;t=np.tile(np.arange(8),R)
        for step in range(10):
            p=r.random((b,len(data))).argsort(1)
            keys=data[p[:,:8]].reshape(b,n,-1)
            q=data[p[:,8:8+R]].reshape(b,R*8,-1)
            y=np.tile(np.eye(8),(b,8,1))
            def log(m,a,z):
                for j in range(b):rows.append((seed,dom,step*b+j,gate,m,*measure(a[j],z[j],t)))
            kn=keys.transpose(0,2,1);sim=q@kn
            for m,v in [('centroid',sim@y),('nearest',np.eye(8)[sim.argmax(-1)%8]),('ridge',q@np.linalg.solve(kn@keys+np.eye(32),kn@y))]:
                log(m,v,v)
            def calc():
                plan=plans(r,b,n);x=plan['single'][0]
                plan['cube8']=[x[:,order] for order in cube(n)]
                plan['parity8']=[x[:,order] for order in parity(n,4)]
                def f(orders):
                    S=np.zeros((b,32,8))
                    for j in orders.T:
                        key=keys[np.arange(b),j];v=y[np.arange(b),j]
                        S+=gate*key[:,:,None]*(v-np.einsum('bi,bij->bj',key,S))[:,None,:]
                    return S
                return combine(plan,f)
            a,z=calc(),calc()
            for m in a:log(m,q@a[m],q@z[m])
    pd.DataFrame(rows,columns='seed domain episode gain method acc flip var'.split()).to_csv(f'neural/{seed}.csv',index=False)
if __name__=='__main__':
    Path('neural').mkdir(exist_ok=True)
    with Pool(5) as pool:pool.map(task_text,range(5))
