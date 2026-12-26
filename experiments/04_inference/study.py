from model import *
import pandas as pd
from multiprocessing import Pool
def fast(w,i,y,q):
    # Propagate the read vector backward through the linear state updates.
    K,G,_=params(w);u=K[q].copy();b,l=i.shape
    a=np.zeros((b,l))
    for t in reversed(range(l)):
        j=i[:,t];k=K[j];g=G[j]
        a[:,t]=(u*k).sum(1)
        if g.shape[1]==1:
            a[:,t]*=g[:,0];u-=a[:,t,None]*k
        else:u*=g
    return np.bincount((y+C*np.arange(b)[:,None]).ravel(),a.ravel(),minlength=b*C).reshape(b,C)
def gap(o):
    z=np.sort(o,axis=-1);return z[..., -1]-z[..., -2]
def job(args):
    name,seed=args;w=np.load(f'{name}{seed}.npy');K=params(w)[0];rows=[]
    for l in [20,32]:
        r=np.random.default_rng(811000+seed*100+l)
        cal=sample(r,4000,l);s=fast(w,*cal)
        assert np.allclose(s,run(w,cal),atol=1e-11,rtol=0)
        cuts=np.quantile(gap(s),[1/3,1/6,.1])
        for batch in range(20):
            b=500;i,y,q=sample(r,b,l);target=i==q[:,None];lab=y[target];ix=np.arange(b);I=ix[:,None]
            def order(j):return fast(w,i[I,j],y[I,j],q)
            o=fast(w,i,y,q)
            aux=np.zeros((4,b,C));sums={}
            for step in range(1,7):
                for z in range(4):aux[z]+=order(r.random(i.shape).argsort(1))
                if step in (1,3,6):sums[step]=aux.copy()
            for near in (False,True):
                score=np.abs(np.einsum('bld,bd->bl',K[i],K[q])) if near else r.random(i.shape)
                score[target]=2
                a,c=score.argsort(1)[:,:2].T
                j=np.tile(np.arange(l),(b,1));j[ix,a]=c;j[ix,c]=a
                p=order(j)
                def record(policy,x,z,g,h,k):
                    x=np.broadcast_to(x.argmax(-1),(4,b));z=np.broadcast_to(z.argmax(-1),(4,b))
                    def off(t,u):return ((t[:,None]!=u[None,:]).sum()-(t!=u).sum())/(12*b)
                    cross=off(x,z);noise=(off(x,x)+off(z,z))/2
                    rows.append(dict(model=name,seed=seed,length=l,batch=batch,near=near,policy=policy,
                        accuracy=((x==lab).mean()+(z==lab).mean())/2,raw=cross,noise=noise,adjusted=cross-noise,
                        shared=(x!=z).mean(),route=(g!=h).mean(),passes=1+k*(g.mean()+h.mean())/2))
                one=np.ones(b,bool)
                record('single',o,p,one,one,0)
                record('reverse',o+order(np.tile(np.arange(l)[::-1],(b,1))),p+order(j[:,::-1]),one,one,1)
                for policy,k,cut in [('shuffle1',1,np.inf),('shuffle3',3,np.inf),('third3',3,cuts[0]),('sixth6',6,cuts[1]),('tenth3',3,cuts[2])]:
                    g=gap(o)<cut;h=gap(p)<cut
                    record(policy,o+sums[k]*g[:,None],p+sums[k]*h[:,None],g,h,k)
    print(args,flush=True);return rows
if __name__=='__main__':
    with Pool(5) as pool:rows=pool.map(job,[(n,s) for n in ['delta','diag'] for s in range(5)])
    d=pd.DataFrame(sum(rows,[]));d.to_csv('batches.csv',index=False)
    d.groupby(['model','length','near','policy','seed']).mean().drop(columns='batch').to_csv('seeds.csv')
