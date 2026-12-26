"""Single-worker inference with exact, tiled causal attention. Linux RSS includes Python."""
import split as s
import numpy as np, json, sys, subprocess, time, resource, csv
def tiled(w,x,n,tile=128):
    b,t,_=x.shape
    D,H=s.D,s.H
    z=x@w['input']
    def heads(p):return p.reshape(b,t,H,D//H).transpose(0,2,1,3)
    slopes=np.array([5.,2.,.5,.125,.03125,.0078125,0.,0.],dtype='f')[:,None,None]
    pref=np.array([1,1,0,0,0,0,0,0],dtype='f')[:,None,None]
    for l in range(s.L):
        j=str(l)
        q,k,v=map(heads,np.split(s.norm(z)[0]@w[j+'qkv'],3,axis=2))
        h=np.empty((b,t,D),dtype='f')
        for lo in range(0,t,tile):
            hi=min(lo+tile,t)
            rows=np.arange(lo,hi)[:,None];cols=np.arange(hi)[None,:]
            delta=(np.minimum(rows,n)-np.minimum(cols,n)).astype('f')
            allow=((cols<n)&(delta>=0))|(rows==cols)
            a=q[:,:,lo:hi]@k[:,:,:hi].swapaxes(-2,-1)
            a*=.25
            a-=slopes*np.abs(delta-pref)
            a[:,:,~allow]=-1e8
            a-=a.max(-1,keepdims=True)
            np.exp(a,out=a);a/=a.sum(-1,keepdims=True)
            h[:,lo:hi]=(a@v[:,:,:hi]).transpose(0,2,1,3).reshape(b,hi-lo,D)
            del a
        z+=h@w[j+'o']
        z+=np.maximum(s.norm(z)[0]@w[j+'up'],0)@w[j+'down']
    return s.norm(z[:,n:])[0]@w['out']
def case(n,engine):
    rng=np.random.default_rng(34313+n)
    w=dict(np.load('weights/split0.npz'))
    data=np.load('projections.npz')['inkscape']
    rows=data[rng.choice(len(data),n//8+1,replace=False)].reshape(-1,96)
    x=np.zeros((1,2*n+8,105),dtype='f')
    idx=rng.permutation(n)
    x[0,:2*n:2,:96]=rows[idx]*4
    x[0,1:2*n:2,96:104]=np.eye(8)[rng.permutation(8)[idx%8]]*2
    x[0,2*n:,:96]=rows[n:]*4;x[0,2*n:,-1]=2
    start=time.perf_counter()
    y=tiled(w,x,2*n) if engine=='tiled' else s.forward(w,x,2*n,'split')
    seconds=time.perf_counter()-start
    assert np.isfinite(y).all()
    print(json.dumps([seconds,resource.getrusage(0).ru_maxrss/1024,y.tolist()]))
if __name__=='__main__':
    if len(sys.argv)>1:case(int(sys.argv[1]),sys.argv[2]);sys.exit()
    with open('bench.csv','w') as f:
        writer=csv.writer(f);writer.writerow(['records','positions','method','seconds','peak_mib','max_abs_vs_dense','top1_same'])
        for n in [16,64,128,256,512,1024,2048,4096]:
            ref=None
            for kind in (['dense','tiled'] if n<=1024 else ['tiled']):
                sec,rss,res=json.loads(subprocess.check_output([sys.executable,__file__,str(n),kind]))
                err=same=''
                if ref is not None:
                    err=np.max(np.abs(np.array(res)-ref));same=(np.argmax(res,-1)==np.argmax(ref,-1)).sum()
                    np.testing.assert_allclose(res,ref,atol=3e-4,rtol=1e-4)
                row=[n,n*2+8,kind,sec,rss,err,same]
                writer.writerow(row);f.flush(); print(row,flush=True)
                ref=np.array(res)
