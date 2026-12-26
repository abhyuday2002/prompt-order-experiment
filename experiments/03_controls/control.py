"""Run beside model.py and delta0.npy ... delta4.npy with python control.py."""
from model import *
import pandas as pd
from multiprocessing import Pool
def test(seed):
    rows=[]
    w=np.load(f'delta{seed}.npy')
    K=params(w)[0]
    for near in [True,False]:
        for l in [20,32]:
            r=np.random.default_rng(350000+seed*1000+2*l+near)
            b=1000;ix=np.arange(b);I=ix[:,None]
            for step in range(24):
                i,y,q=sample(r,b,l)
                target=i==q[:,None];label=y[target]
                sim=np.abs(np.einsum('bld,bd->bl',K[i],K[q]))
                score=sim if near else r.random(i.shape)
                score[target]=2
                a,c=score.argsort(1)[:,:2].T
                j=np.tile(np.arange(l),(b,1));j[ix,a]=c;j[ix,c]=a
                o=run(w,(i,y,q));s=run(w,(i[I,j],y[I,j],q))
                def gap(t):
                    v=np.sort(t);return v[:,-1]-v[:,-2]
                if step<4:
                    if step==0:cal=[]
                    cal.extend(gap(o))
                    continue
                cut=np.quantile(cal,.1)
                u=gap(o)<cut;v=gap(s)<cut
                base=o.argmax(1);swap=s.argmax(1)
                # For unique IDs, fresh random permutations have identical distribution
                # for either order. Draw two iid auxiliary sets per item needing replay.
                h=np.where(u|v)[0]
                def replay():
                    aux=np.zeros_like(o)
                    for _ in range(3):
                        p=r.random((len(h),l)).argsort(1)
                        aux[h]+=run(w,(i[h[:,None],p],y[h[:,None],p],q[h]))
                    return aux
                def predict(t,g,d):return (t+g[:,None]*d).argmax(1)
                d,e=replay(),replay()
                x,z=predict(o,u,d),predict(o,u,e)
                f,g=predict(s,v,d),predict(s,v,e)
                diff=lambda a,b: (a!=b).mean()
                cross=(diff(x,g)+diff(z,f))/2
                noise=(diff(x,z)+diff(f,g))/2
                rows.append(dict(seed=seed,near=near,length=l,base_acc=(base==label).mean(),
                   acc=((x==label).mean()+(z==label).mean())/2,base=diff(base,swap),
                   cross=cross,noise=noise,adjusted=cross-noise,shared=(diff(x,f)+diff(z,g))/2,
                   route_change=diff(u,v),rate=u.mean()))
    return rows
if __name__=='__main__':
    with Pool(5) as pool: d=pd.DataFrame(sum(pool.map(test,range(5)),[]))
    t=d.groupby(['near','length','seed']).mean()
    t.to_csv('control.csv');print(t.groupby(['near','length']).mean().to_string())
    print(t.loc[True,32,:][['base','adjusted','shared']])
