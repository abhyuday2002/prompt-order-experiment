from study import *
def check(task):
    name,seed=task;w=np.load(f'{name}{seed}.npy');rows=[]
    for l in [20,32,48]:
        r=np.random.default_rng(911000+100*seed+l)
        for step in range(20):
            b=500;i,y,q=sample(r,b,l);I=np.arange(b)[:,None];label=y[i==q[:,None]]
            def score(j):return fast(w,i[I,j],y[I,j],q)
            original=np.tile(np.arange(l),(b,1));rand=r.random(i.shape).argsort(1)
            x=score(original);f=score(rand)
            for key,val in {'single':x,'reverse':x+score(original[:,::-1]),'random':x+f,
                'rotate':x+score(np.roll(original,l//2,axis=1)),
                'reverse_blocks':x+score(original.reshape(b,4,-1)[:,::-1].reshape(b,l)),
                'random_reverse':f+score(rand[:,::-1]),'shuffle4':x+f+sum(score(r.random(i.shape).argsort(1)) for _ in range(2))}.items():
                rows.append(dict(model=name,seed=seed,length=l,policy=key,accuracy=(val.argmax(1)==label).mean()))
    return rows
if __name__=='__main__':
    with Pool(5) as pool:r=pool.map(check,[(n,s) for n in ['delta','diag'] for s in range(5)])
    t=pd.DataFrame(sum(r,[])).groupby(['model','length','seed','policy']).accuracy.mean().unstack()
    t.to_csv('orders.csv');print(t.groupby(['model','length']).mean().round(5).to_string())
