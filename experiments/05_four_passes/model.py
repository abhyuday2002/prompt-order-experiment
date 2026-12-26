import numpy as np
D,N,C=24,64,8
def sample(r,b,l):
    i=r.random((b,N)).argsort(1)[:,:l]
    return i,r.integers(C,size=i.shape),i[np.arange(b),r.integers(l,size=b)]
def init(r,delta):
    return np.c_[r.normal(size=(N,D))*.25,np.full((N,1 if delta else D),1.5 if delta else 4.)]
def params(w):
    z=w[:,:D]; n=np.linalg.norm(z,axis=1,keepdims=True)
    return z/n,1/(1+np.exp(-w[:,D:])),n
def dot(k,s):return np.einsum('bi,bij->bj',k,s)
def outer(x,y):return x[:,:,None]*y[:,None,:]
def run(w,data,grad=False):
    i,y,q=data; b,l=i.shape; ix=np.arange(b); K,G,n=params(w); delta=G.shape[1]==1
    s=np.zeros((b,D,C)); cache=[]; V=np.eye(C)
    for t in range(l):
        j=i[:,t];k=K[j];g=G[j];v=V[y[:,t]]
        if grad:cache.append(s)
        if delta:s=s+outer(k,g*(v-dot(k,s)))
        else:s=s*g[:,:,None]+outer(k,v)
    out=dot(K[q],s)
    if not grad:return out
    label=y[ix,(i==q[:,None]).argmax(1)]
    p=np.exp(10*(out-out.max(1,keepdims=True)));p/=p.sum(1,keepdims=True)
    loss=-np.log(p[ix,label]).mean()
    p[ix,label]-=1;p*=10/b
    dk=np.zeros_like(K);dg=np.zeros_like(G)
    np.add.at(dk,q,np.einsum('bij,bj->bi',s,p))
    h=outer(K[q],p)
    for t in reversed(range(l)):
        s=cache[t];j=i[:,t];k=K[j];g=G[j];v=V[y[:,t]]
        if delta:
            e=v-dot(k,s);u=dot(k,h)
            a=g*(np.einsum('bij,bj->bi',h,e)-np.einsum('bij,bj->bi',s,u))
            z=(e*u).sum(1,keepdims=True)
            h=h-outer(k,g*u)
        else:
            a=np.einsum('bij,bj->bi',h,v);z=(h*s).sum(2)
            h=h*g[:,:,None]
        np.add.at(dk,j,a);np.add.at(dg,j,z)
    return loss,np.c_[(dk-K*(dk*K).sum(1,keepdims=True))/n,dg*G*(1-G)]
def train(job):
    name,seed=job;r=np.random.default_rng(seed);w=init(r,name=='delta')
    d=sample(r,16,10);u=r.normal(size=w.shape);eps=1e-6
    fd=(run(w+eps*u,d,True)[0]-run(w-eps*u,d,True)[0])/(2*eps)
    assert abs(fd-(run(w,d,True)[1]*u).sum())<1e-6
    m=v=0
    for t in range(1,1201):
        loss,g=run(w,sample(r,128,10),True)
        m=.9*m+.1*g;v=.999*v+.001*g*g
        w-=.012*(1-.9*t/1200)*m/(1-.9**t)/(np.sqrt(v/(1-.999**t))+1e-8)
    np.save(f'{name}{seed}',w)
    print(job,loss,params(w)[1].mean(),flush=True)
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(5) as pool:pool.map(train,[(n,s) for s in range(5) for n in ['delta','diag']])
