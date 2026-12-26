"""Fresh examples. Route independently per orientation using raw margin.
Auxiliary permutations are independently sampled for each orientation."""
from evaluate import *
def trial(w,r,l,near,b=1000):
    i,y,q=sample(r,b,l);ix=np.arange(b);K,G,_=params(w)
    pos=(i==q[:,None]).argmax(1);label=y[ix,pos]
    sim=np.abs(np.einsum('bld,bd->bl',K[i],K[q]))
    choice=sim.copy() if near else r.random(i.shape)
    choice[ix,pos]=2
    a,c=np.sort(choice.argsort(1)[:,:2],axis=1).T
    j=np.tile(np.arange(l),(b,1));j[ix,a]=c;j[ix,c]=a
    def scores(ids,ys):
        def perm():
            p=r.random(ids.shape).argsort(1)
            return run(w,(ids[ix[:,None],p],ys[ix[:,None],p],q))
        o=run(w,(ids,ys,q));s=np.sort(o)
        return np.c_[s[:,-1]-s[:,-2],o.argmax(1),(o+sum(perm() for _ in range(3))).argmax(1)]
    return np.c_[scores(i,y),scores(i[ix[:,None],j],y[ix[:,None],j]),label]
def check(seed):
    rows=[]
    for near in [True,False]:
        for l in [10,20,32]:
            w=np.load(f'delta{seed}.npy')
            r=np.random.default_rng(200000+seed*1000+l*2+near)
            d=np.vstack([trial(w,r,l,near) for _ in range(16)])
            threshold=np.quantile(d[:4000,0],.1)
            m,x,u,n,z,v,y=d[4000:].T
            a=np.where(m<threshold,u,x);b=np.where(n<threshold,v,z)
            good=x==y;bad=z[good]!=y[good]
            rows.append(dict(seed=seed,near=near,length=l,n=len(m),threshold=threshold,
                rate=(m<threshold).mean(),accuracy=good.mean(),after=(a==y).mean(),
                flip=(x!=z).mean(),after_flip=(a!=b).mean(),
                errors=bad.sum(),margin_auc=roc_auc_score(bad,-m[good]) if bad.any() else np.nan))
    return rows
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(5) as pool: rows=pool.map(check,range(5))
    pd.DataFrame(sum(rows,[])).to_csv('independent.csv',index=False)
