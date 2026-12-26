from model import *
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
def batch(w,r,l,near,b=1000):
    i,y,q=sample(r,b,l);ix=np.arange(b);K,G,_=params(w)
    pos=(i==q[:,None]).argmax(1);label=y[ix,pos]
    k=K[i];sim=np.abs(np.einsum('bld,bd->bl',k,K[q]))
    choice=sim.copy() if near else r.random(i.shape)
    choice[ix,pos]=2
    a,c=np.sort(choice.argsort(1)[:,:2],axis=1).T
    j=np.tile(np.arange(l),(b,1));j[ix,a]=c;j[ix,c]=a
    def score(j):
        return run(w,(i[ix[:,None],j],y[ix[:,None],j],q))
    o=run(w,(i,y,q));sw=score(j)
    alt=sum(score(r.random(i.shape).argsort(1)) for _ in range(3))
    p=np.exp(10*(o-o.max(1,keepdims=True)));p/=p.sum(1,keepdims=True)
    s=np.sort(o);m=s[:,-1]-s[:,-2]
    t=np.arange(l);mid=(t>a[:,None])&(t<c[:,None])
    x,z=k[ix,a],k[ix,c]
    h=np.abs(np.einsum('bld,bd->bl',k,x))+np.abs(np.einsum('bld,bd->bl',k,z))
    path=mid*h*sim
    f=np.c_[m,p.max(1),-(p*np.log(p)).sum(1),pos,a,c,c-a,
            sim[ix,a],sim[ix,c],abs((x*z).sum(1)),path.sum(1),path.max(1),
            np.linalg.norm(path,axis=1),np.linalg.norm(sim,axis=1)]
    u,v=o.argmax(1),sw.argmax(1)
    return np.c_[f,u==label,v==label,u!=v,(o+alt).argmax(1)==label,(sw+alt).argmax(1)==label,(o+alt).argmax(1)!=(sw+alt).argmax(1)]
def evaluate(job):
    name,seed=job;w=np.load(f'{name}{seed}.npy');rows=[]
    for near in [True,False]:
        for l in [10,20,32]:
            r=np.random.default_rng(100000+seed*1000+l*2+near)
            d=np.vstack([batch(w,r,l,near) for _ in range(20)])
            # risk models train only on originally correct examples
            tr=d[:8000];te=d[8000:];tr=tr[tr[:,-6]==1]
            good=te[:,-6]==1;failure=te[good,-5]==0
            row=dict(model=name,seed=seed,near=near,length=l,n=len(te),accuracy=good.mean(),
                     swapped=te[:,-5].mean(),flip=te[:,-4].mean(),errors=failure.sum(),risk=failure.mean(),
                     overlap=te[:,7:9].mean())
            for tag,end in [('confidence',3),('position',7),('direct',9),('geometry',14)]:
                if (tr[:,-5]==0).sum()<10 or failure.sum()<5:continue
                clf=HistGradientBoostingClassifier(max_iter=50,max_leaf_nodes=7,l2_regularization=2,random_state=1)
                clf.fit(tr[:,:end],1-tr[:,-5])
                pred=clf.predict_proba(te[:,:end])[:,1]
                row[tag]=roc_auc_score(failure,pred[good])
                row[tag+'_ap']=average_precision_score(failure,pred[good])
                # replay both orders for same selected pairs; common auxiliary orders
                sel=pred.argsort()[-len(te)//10:]
                for key,idx in [('accuracy',0),('flip',2)]:
                    row[tag+'_'+key]=row[key]+(te[sel,idx-3]-te[sel,idx-6]).sum()/len(te)
            rows.append(row)
    pd.DataFrame(rows).to_csv(f'{name}{seed}.csv',index=False)
    print(job,flush=True)
if __name__=='__main__':
    from multiprocessing import Pool
    jobs=[(n,s) for s in range(5) for n in ['delta','diag']]
    with Pool(5) as pool:pool.map(evaluate,jobs)
    pd.concat([pd.read_csv(f'{n}{s}.csv') for n,s in jobs]).to_csv('metrics.csv',index=False)
