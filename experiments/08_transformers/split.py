"""CPU-only Transformers for episodic classification. Separate feature and label tokens per demonstration."""
import numpy as np
from functools import lru_cache
import time,resource,json,sys
from pathlib import Path
from multiprocessing import Pool
D,H,L=128,8,6
TEST=['inkscape','glib20','thunar','kio6']
TRAIN=['gimp30','gtk30-properties']

def weights(r):
    def init(x,y,scale=1):
        return (r.normal(size=(x,y))*scale/np.sqrt(x)).astype('f')
    w={'input':init(105,D),'out':init(D,8,.5)}
    for l in range(L):
        for name,m in [('qkv',init(D,3*D)),('o',init(D,D,.45)),
                       ('up',init(D,4*D)),('down',init(4*D,D,.45))]:
            w[str(l)+name]=m
    return w

@lru_cache(maxsize=64)
def mask(n,t,mode):
    # Distinct query tokens never attend to one another. Each is at position n.
    positions=np.minimum(np.arange(t),n)
    delta=positions[:,None]-positions
    allow=(np.arange(t)[None,:]<n)
    if mode!='set':
        allow=allow&(delta>=0)
    allow=allow|np.eye(t,dtype=bool)
    slopes=np.array([5.,2.,.5,.125,.03125,.0078125,0.,0.]) if mode=='split' else np.zeros(H)
    if mode=='split':
        pref=np.array([1,1,0,0,0,0,0,0])[:,None,None]
        return np.where(allow,-slopes[:,None,None]*np.abs(delta-pref),-1e8).astype('f')
    return np.where(allow,-slopes[:,None,None]*delta,-1e8).astype('f')

def norm(x):
    s=1/np.sqrt((x*x).mean(-1,keepdims=True)+1e-5)
    return x*s,s

def dn(g,u,s):
    return s*(g-u*(u*g).mean(-1,keepdims=True))

def softmax(x):
    z=np.exp(x-x.max(-1,keepdims=True))
    return z/z.sum(-1,keepdims=True)

def gw(x,y):
    return x.reshape(-1,x.shape[-1]).T@y.reshape(-1,y.shape[-1])

def forward(w,x,n,mode,labels=None):
    b,t,_=x.shape
    grad=labels is not None
    z=x@w['input']
    cache=[]
    def split(p):
        return p.reshape(b,t,H,D//H).transpose(0,2,1,3)
    def merge(p):
        return p.transpose(0,2,1,3).reshape(b,t,D)
    for l in range(L):
        j=str(l)
        u,s=norm(z)
        q,k,v=map(split,np.split(u@w[j+'qkv'],3,axis=2))
        a=softmax((q@k.swapaxes(-2,-1))*.25+mask(n,t,mode))
        h=merge(a@v)
        z=z+h@w[j+'o']
        y,r=norm(z)
        f=np.maximum(y@w[j+'up'],0)
        z=z+f@w[j+'down']
        if grad:cache.append((u,s,q,k,v,a,h,y,r,f))
    y,r=norm(z[:,n:])
    logits=y@w['out']
    if not grad:return logits
    p=softmax(logits)
    loss=-np.sum(np.log(p+1e-30)*labels)/(b*(t-n))
    acc=(logits.argmax(-1)==labels.argmax(-1)).mean()
    dp=(p-labels)/(b*(t-n))
    g={'out':gw(y,dp)}
    dz=np.zeros_like(z);dz[:,n:]=dn(dp@w['out'].T,y,r)
    for l in reversed(range(L)):
        j=str(l)
        u,s,q,k,v,a,h,y,r,f=cache.pop()
        g[j+'down']=gw(f,dz)
        df=(dz@w[j+'down'].T)*(f>0)
        g[j+'up']=gw(y,df)
        dz+=dn(df@w[j+'up'].T,y,r)
        g[j+'o']=gw(h,dz)
        dh=split(dz@w[j+'o'].T)
        dv=a.swapaxes(-2,-1)@dh
        da=dh@v.swapaxes(-2,-1)
        ds=.25*a*(da-(da*a).sum(-1,keepdims=True))
        dg=np.concatenate([merge(ds@k),merge(ds.swapaxes(-2,-1)@q),merge(dv)],axis=-1)
        g[j+'qkv']=gw(u,dg)
        dz+=dn(dg@w[j+'qkv'].T,u,s)
    g['input']=gw(x,dz)
    return loss,acc,g

def episode(data,r,b,shots,queries=1,shuffle=True):
    count=shots+queries
    ids=r.integers(len(data),size=(b,count))
    while True:
        bad=(np.diff(np.sort(ids,1),axis=1)==0).any(1)
        if not bad.any():break
        ids[bad]=r.integers(len(data),size=(bad.sum(),count))
    n=8*shots
    f=data[ids].reshape(b,-1,96)
    p=r.random((b,8)).argsort(1)
    a=np.eye(8,dtype='f')[p]
    x=np.zeros((b,8*count,105),dtype='f')
    x[:,:,:96]=f*4
    x[:,:n,96:104]=np.tile(a,(1,shots,1))*2
    x[:,n:,-1]=2
    if shuffle:
        perm=r.random((b,n)).argsort(1)
        x[:,:n]=x[np.arange(b)[:,None],perm]
    # Interleave feature tokens with separate pure-label tokens.
    out=np.zeros((b,2*n+queries*8,105),dtype=x.dtype)
    out[:,:2*n:2,:96]=x[:,:n,:96]
    out[:,1:2*n:2,96:104]=x[:,:n,96:104]
    out[:,2*n:]=x[:,n:]
    return out,np.tile(a,(1,queries,1))

def verify():
    r=np.random.default_rng(8);d=np.load('projections.npz')
    x,y=episode(d['gimp30'],r,2,1)
    x=x.astype(float)
    w={k:v.astype(float) for k,v in weights(r).items()}
    print('Parameters:',sum(z.size for z in w.values()))
    for mode in ['split']:
        loss,acc,g=forward(w,x,16,mode,y)
        for _ in range(3):
            v={k:r.normal(size=z.shape)*.01 for k,z in w.items()}
            def shift(e):return forward({k:w[k]+e*v[k] for k in w},x,16,mode,y)[0]
            eps=1e-8
            exact=sum((g[k]*v[k]).sum() for k in w)
            num=(shift(eps)-shift(-eps))/(2*eps);print("directional derivative",exact,num)
            np.testing.assert_allclose(exact,num,atol=1e-6,rtol=2e-5)
        f=forward(w,x,16,mode)
        single=np.concatenate([forward(w,x[:,list(range(16))+[i]],16,mode) for i in range(16,24)],1)
        np.testing.assert_allclose(f,single,atol=1e-10,rtol=0)
        if mode=='set':
            np.testing.assert_allclose(f,forward(w,x[:,list(range(15,-1,-1))+list(range(16,24))],16,mode),atol=1e-10)
        print(mode,'gradient and query isolation OK')

def train(job):
    mode,seed,steps=job;start=time.perf_counter()
    r=np.random.default_rng(87601+seed);w=weights(r)
    m={k:0 for k in w};v=m.copy();src=np.load('projections.npz')
    data=[src[d] for d in TRAIN];history=[]
    for t in range(1,steps+1):
        x,y=episode(data[r.integers(2)],r,8,2)
        loss,acc,g=forward(w,x,32,mode,y)
        lr=.00085*min(1,t/60)*(.15+.85*(1+np.cos(np.pi*t/steps))/2)
        for k in w:
            m[k]=.9*m[k]+.1*g[k];v[k]=.99*v[k]+.01*g[k]*g[k]
            w[k]-=lr*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.99**t))+1e-8)
        history.append((t,float(loss),float(acc)))
        if t in [100,500,1000,steps]:
            print(mode,seed,t,np.round(np.mean(history[-100:],axis=0)[1:],4),round(time.perf_counter()-start,2),flush=True)
    path=f'weights/{mode}{seed}'
    np.savez(path,**w)
    json.dump(dict(elapsed=time.perf_counter()-start,peak_mib=resource.getrusage(0).ru_maxrss/1024,log=history),open(path+'.json','w'))

if __name__=='__main__':
    verify()
    if '--train' in sys.argv:
        Path('weights').mkdir(exist_ok=True)
        start=time.perf_counter()
        with Pool(5) as pool:pool.map(train,[(m,s,1600) for m in ['split'] for s in range(5)])
        print('Overall elapsed',time.perf_counter()-start)
