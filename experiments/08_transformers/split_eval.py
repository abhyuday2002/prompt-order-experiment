from split import *
from orders import cube
import pandas as pd

def load_model(mode,seed):
    with np.load(f'weights/{mode}{seed}.npz') as w:return dict(w)
def assess(job):
    mode,seed=job
    for _ in range(120):
        if Path(f'weights/{mode}{seed}.json').exists():break
        time.sleep(1)
    w=load_model(mode,seed)
    start=time.perf_counter();rows=[];data=np.load('projections.npz')
    for d,domain in enumerate(TEST):
        feats=data[domain]
        for n in (8,16,32,64,128):
            b=4;I=np.arange(b)[:,None]
            r=np.random.default_rng(90000+4000*seed+500*d+n)
            for t in range(4):
                x,y=episode(feats,r,b,n//8,queries=2,shuffle=False)
                truth=y.argmax(-1)
                def estimate():
                    p=r.random((4,b,n)).argsort(-1)
                    def f(o):
                        z=x.copy();z[:,:2*n:2]=x[I,2*o];z[:,1:2*n:2]=x[I,2*o+1]
                        return forward(w,z,2*n,mode).astype(float)
                    orbit=np.stack([f(p[0][:,q]) for q in cube(n)])
                    ctrl=[f(q) for q in p[1:]]
                    out={'one':orbit[0],'reverse':orbit[[0,7]].mean(0),'all8':orbit.mean(0),
                         'iid4':(orbit[0]+sum(ctrl))/4,
                         'pairs':(orbit[0]+orbit[7]+ctrl[0]+f(p[1,:,::-1]))/4}
                    for mask in range(1,8):
                        ix=[v for v in range(8) if (v&mask).bit_count()%2==0]
                        name={6:'half',7:'parity'}.get(mask,f'mask{mask}')
                        out[name]=orbit[ix].mean(0)
                    return out
                a,z=estimate(),estimate()
                for m in a:
                    label1=a[m].argmax(-1);label2=z[m].argmax(-1)
                    da=a[m]-z[m];da-=da.mean(-1,keepdims=True)
                    va=.5*(da**2).sum(-1).mean(-1)
                    acc=((label1==truth).mean(-1)+(label2==truth).mean(-1))/2
                    flip=(label1!=label2).mean(-1)
                    def energy(o):
                        e=o[m]-o['all8'];e-=e.mean(-1,keepdims=True)
                        return (e**2).sum(-1).mean(-1)
                    ec=(energy(a)+energy(z))/2
                    for j in range(b):rows.append((mode,seed,domain,n,b*t+j,m,va[j],acc[j],flip[j],ec[j]))
    pd.DataFrame(rows,columns='mode seed domain n episode method variance accuracy disagreement energy'.split()).to_csv(f'results/{mode}{seed}.csv',index=False)
    print(mode,seed,round(time.perf_counter()-start,2),resource.getrusage(0).ru_maxrss/1024,flush=True)
if __name__=='__main__':
    start=time.perf_counter();Path('results').mkdir(exist_ok=True)
    with Pool(5) as pool:pool.map(assess,[(m,s) for m in ['split'] for s in range(5)])
    print('Total evaluation seconds',time.perf_counter()-start)
