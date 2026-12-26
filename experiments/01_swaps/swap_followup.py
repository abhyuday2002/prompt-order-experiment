"""Python 3 + numpy. Run python swap_followup.py > results.csv.
Independent seeds; matched background counts, not total lengths across hops.
X,Y are e1,e2. Target e0 maps to class 0. Unit step delta memory.
"""
import numpy as np
def unit(z):
    return z/np.linalg.norm(z,axis=1,keepdims=True)
def write(s,k,v):
    s+=k[:,:,None]*(v-np.einsum('bi,bij->bj',k,s))[:,None,:]
def run():
    print('seed,bg,condition,hops,pairs,correct_Xfirst,correct_Yfirst,flips,Xonly_correct,Yonly_correct,mean_L2')
    E,V=np.eye(64),np.eye(16)
    B=500
    for seed in range(10):
        r=np.random.default_rng(9210+seed)
        totals={}
        for _ in range(4):
            prefix=np.zeros((B,64,16))
            prefix[:,0,0]=1
            for n in range(41):
                if n: write(prefix,unit(r.normal(size=(B,64))),V[r.integers(16,size=B)])
                if n not in (8,12,16,20,28,32,36,40): continue
                x,y,last,*other=V[r.integers(16,size=(6,B))]
                z=r.normal(size=(B,64))
                for kind,h in [('cut',1),('isotropic',1),('fixed',1),('chain',1),('chain',2),('chain',3),('chain',4),('cut',4)]:
                    if n>20 and kind!='isotropic': continue
                    a,b=prefix.copy(),prefix.copy()
                    a[:,1]=x
                    b[:,2]=y
                    prev=1
                    for i in range(h-1):
                        k=np.broadcast_to(.6*E[prev]+.8*E[3+i],(B,64))
                        for s in (a,b): write(s,k,other[i])
                        prev=3+i
                    if kind=='isotropic': k=unit(z)
                    elif kind=='fixed': k=.45*E[0]+np.sqrt(1-.45**2)*unit(z*(1-E[0]))
                    else:
                        c=.6 if kind=='chain' else 0.
                        k=np.broadcast_to(.45*E[0]+c*E[prev]+np.sqrt(1-.45**2-c*c)*E[7],(B,64))
                    for s in (a,b): write(s,k,last)
                    a[:,2]=y
                    b[:,1]=x
                    u,v=a[:,0],b[:,0]
                    if kind=='cut': assert np.array_equal(u,v)
                    if kind=='chain':
                        assert np.allclose(u-v,-.45*.6*(-.48)**(h-1)*(x-prefix[:,1]),rtol=0,atol=1e-12)
                    p,q=u.argmax(1),v.argmax(1)
                    totals.setdefault((n,kind,h),np.zeros(6))[:]+=[(p==0).sum(),(q==0).sum(),(p!=q).sum(),((p==0)&(q!=0)).sum(),((q==0)&(p!=0)).sum(),np.linalg.norm(u-v,axis=1).sum()]
        for key,t in totals.items(): print(seed,*key,B*4,*t[:5].astype(int),t[5]/(B*4),sep=',',flush=True)
if __name__=='__main__':run()
