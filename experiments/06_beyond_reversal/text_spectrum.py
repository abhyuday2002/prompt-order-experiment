from compare import *
from pathlib import Path
def task_text(seed):
    W=np.load(f'language{seed}.npz');gate=float(W['gate']);src=np.load('projections.npz')
    rows=[]
    for k,dom in enumerate(['inkscape','glib20','thunar','kio6']):
        data=src[dom].astype(float)@W['W'];data/=np.linalg.norm(data,axis=2,keepdims=True)
        r=np.random.default_rng(921070+seed*100+k)
        n=64;b=20;R=32;t=np.tile(np.arange(8),R)
        for step in range(5):
            p=r.random((b,len(data))).argsort(1)
            keys=data[p[:,:8]].reshape(b,n,-1)
            q=data[p[:,8:8+R]].reshape(b,R*8,-1)
            y=np.tile(np.eye(8),(b,8,1))
            def calc():
                x=r.random((b,n)).argsort(1);plan={}
                plan['cube8']=[x[:,order] for order in cube(n)]
                for mask in range(1,8):plan['mask'+str(mask)]=[x[:,p] for j,p in enumerate(cube(n)) if (j&mask).bit_count()%2==0]
                def f(orders):
                    S=np.zeros((b,32,8))
                    for j in orders.T:
                        key=keys[np.arange(b),j];v=y[np.arange(b),j]
                        S+=gate*key[:,:,None]*(v-np.einsum('bi,bij->bj',key,S))[:,None,:]
                    return S
                return combine(plan,f)
            a,z=calc(),calc()
            for m in a:
                diff=q@(a[m]-a['cube8'])
                diff-=diff.mean(-1,keepdims=True)
                val=measure((q@a[m]).reshape(-1,8),(q@z[m]).reshape(-1,8),np.tile(t,b))
                rows.append((seed,dom,step,m,(diff*diff).sum(-1).mean(),*val))
    pd.DataFrame(rows,columns='seed domain batch method energy acc flip var'.split()).to_csv(f'terms/{seed}.csv',index=False)
if __name__=='__main__':
    Path('terms').mkdir(exist_ok=True)
    with Pool(5) as pool:pool.map(task_text,range(5))
