"""Paired retrieval pilot. Run python retrieval_swap.py with NumPy 2.3.5.
Each row uses 5000 independent prefixes and shared suffixes across conditions.
State S has shape (64,16), write S += k (v - k^T S)^T.
Target key e0 has label 0. Swap e1 and e2 around a fixed bridge b.
At readout e0 the final orthogonal write vanishes. The difference
between outputs is b0 * [b2*(v2-S[2]) - b1*(v1-S[1])].
No positional encoding, gates, training or pretrained weights.
"""
import numpy as np
def write(s,k,v):
    residual=v-np.einsum('bi,bij->bj',k,s)
    s+=k[:,:,None]*residual[:,None,:]
def unit(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True)
def run():
    rng=np.random.default_rng(42)
    E,V=np.eye(64),np.eye(16)
    B=250
    print('length,bridge,pairs,flips,lost,gained,before_correct,after_correct,mean_L2')
    for n in (8,32,64,128,256):
        totals={m:np.zeros(6) for m in ('disconnected','random','aligned')}
        for _ in range(20):
            s=np.zeros((B,64,16))
            s[:,0,0]=1
            for t in range(n-4):
                write(s,unit(rng.normal(size=(B,64))),V[rng.integers(16,size=B)])
            a,c,v=V[rng.integers(16,size=(3,B))]
            z=rng.normal(size=(B,64))
            for m,total in totals.items():
                b=np.zeros_like(z)
                b[:,0]=.45
                if m=='aligned': b[:,1]=.6
                j=1 if m=='random' else 3
                b[:,j:]=unit(z[:,j:])*np.sqrt(1-(b*b).sum(1,keepdims=True))
                def read(i,x,h,y):
                    state=s.copy()
                    state[:,i]=x
                    write(state,b,v)
                    state[:,h]=y
                    return state[:,0].copy()
                x,y=read(1,a,2,c),read(2,c,1,a)
                expected=.45*(b[:,2:3]*(c-s[:,2])-b[:,1:2]*(a-s[:,1]))
                assert np.allclose(x-y,expected,atol=1e-12,rtol=0)
                p,q=x.argmax(1),y.argmax(1)
                total += [(p!=q).sum(),((p==0)&(q!=0)).sum(),
                          ((p!=0)&(q==0)).sum(),(p==0).sum(),(q==0).sum(),
                          np.linalg.norm(x-y,axis=1).sum()]
        for m,t in totals.items():
            print(n,m,B*20,*t[:5].astype(int),round(t[5]/(B*20),6),sep=',')
if __name__=='__main__': run()
