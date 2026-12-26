"""Untrained, order-sensitive online least squares on real images. Each episode resets."""
from design import *
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold
def classify(job):
    fold,shots=job
    X,t=load_digits(return_X_y=True)
    train,test=list(StratifiedKFold(5,shuffle=True,random_state=377).split(X,t))[fold]
    X=X-X[train].mean(0)
    X/=np.linalg.norm(X,axis=1,keepdims=True)
    r=np.random.default_rng(8300+fold+shots*100)
    rows=[];l=shots*10;targets=t[test];query=X[test]
    for episode in range(100):
        ids=np.concatenate([r.choice(train[t[train]==c],shots,replace=False) for c in range(10)])
        keys=X[ids];values=np.eye(10)[t[ids]]
        perms=r.random((2,4,l)).argsort(-1)
        def estimate(a,b,method,gain):
            x=a.argmax(-1);y=b.argmax(-1);d=a-b;d=d-d.mean(-1,keepdims=True)
            rows.append((fold,shots,episode,gain,method,((x==targets).mean()+(y==targets).mean())/2,(x!=y).mean(),.5*(d*d).sum(1).mean()))
        for gain in [.5,1.]:
            def calc(idx):
                cache={}
                def f(order):
                    key=order.tobytes()
                    if key not in cache:
                        S=np.zeros((64,10))
                        for j in order[0]:
                            k=keys[j];S+=gain*np.outer(k,values[j]-k@S)
                        cache[key]=S
                    return cache[key]
                return schemes(f,idx[:,None,:])
            a,b=map(calc,perms)
            for method in a:estimate(query@a[method],query@b[method],method,gain)
        sim=query@keys.T
        for method,o in [('additive',sim@values),('nearest',values[sim.argmax(1)]),
              ('ridge',query@np.linalg.solve(keys.T@keys+np.eye(64),keys.T@values))]:
            estimate(o,o,method,0)
    return rows
if __name__=='__main__':
    with Pool(5) as pool:res=pool.map(classify,[(fold,s) for s in [4,8] for fold in range(5)])
    d=pd.DataFrame(sum(res,[]),columns='fold shots episode gain method accuracy disagree variance'.split())
    d.to_csv('digits.csv',index=False)
    print(d.groupby(['shots','gain','method']).mean(numeric_only=True)[['accuracy','variance']].unstack([0,1]).round(5).to_string())
