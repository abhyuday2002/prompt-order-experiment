"""Learn a shared key/query projection and a scalar gate by differentiating through the writes."""
import numpy as np
from multiprocessing import Pool
from pathlib import Path
from scipy.special import expit
def episode(X,r,b=32):
    # sample different source ids per episode, then permute the 32 labeled writes
    i=r.integers(len(X),size=(b,5))
    while True:
        bad=np.any(np.diff(np.sort(i,axis=1),axis=1)==0,axis=1)
        if not bad.any():break
        i[bad]=r.integers(len(X),size=(bad.sum(),5))
    p=r.random((b,32)).argsort(1)
    x=np.concatenate((X[i[:,:4]].reshape(b,32,96)[np.arange(b)[:,None],p],X[i[:,4]]),axis=1)
    return x,np.eye(8)[p%8]
def loss(w,s,e):
    x,y=e;b=len(x);a=x@w;n=np.linalg.norm(a,axis=2,keepdims=True);z=a/n;g=expit(s)
    cache=[];S=np.zeros((b,w.shape[1],8))
    for t in range(32):
        k=z[:,t]
        err=y[:,t]-np.einsum('bi,bij->bj',k,S);cache.append((S,err))
        S=S+g*k[:,:,None]*err[:,None,:]
    p=10*z[:,32:]@S;p=np.exp(p-p.max(2,keepdims=True));p/=p.sum(2,keepdims=True)
    L=-np.log(p.diagonal(axis1=1,axis2=2)).mean()
    h=10*(p-np.eye(8))/(b*8)
    dz=np.zeros_like(z);dz[:,32:]=h@S.transpose(0,2,1)
    H=z[:,32:].transpose(0,2,1)@h;dg=0.
    for t in reversed(range(32)):
        k=z[:,t];S,err=cache[t]
        u=np.einsum('bi,bij->bj',k,H)
        dz[:,t]=g*(np.einsum('bij,bj->bi',H,err)-np.einsum('bij,bj->bi',S,u))
        dg+=(u*err).sum();H-=g*k[:,:,None]*u[:,None,:]
    da=(dz-z*(dz*z).sum(2,keepdims=True))/n
    return L,(x.transpose(0,2,1)@da).sum(0),dg*g*(1-g)
def train(seed):
    r=np.random.default_rng(6200+seed);data=np.load('projections.npz')
    sets=[data[d].astype(float) for d in ['gimp30','gtk30-properties']]
    W=r.normal(size=(96,32))*.1;theta=np.r_[W.ravel(),1.5]
    f=lambda p,e:loss(p[:-1].reshape(W.shape),p[-1],e)
    e=episode(sets[0],r,4);u=r.normal(size=theta.shape);eps=1e-6
    _,dw,ds=f(theta,e)
    fd=(f(theta+eps*u,e)[0]-f(theta-eps*u,e)[0])/(2*eps)
    np.testing.assert_allclose(fd,u@np.r_[dw.ravel(),ds],rtol=1e-5,atol=1e-6)
    m=v=0;history=[]
    for t in range(1,601):
        L,dw,ds=f(theta,episode(sets[r.integers(2)],r))
        grad=np.r_[dw.ravel(),ds]
        m=.9*m+.1*grad;v=.999*v+.001*grad**2
        theta-=.005*(1-.9*t/600)*m/(1-.9**t)/(np.sqrt(v/(1-.999**t))+1e-8)
        history.append([t,L,expit(theta[-1])])
    np.savez(f'language{seed}.npz',W=theta[:-1].reshape(W.shape),gate=expit(theta[-1]),history=history)
    print(seed,history[-1],flush=True)
if __name__=='__main__':
    with Pool(5) as pool:pool.map(train,range(5))
