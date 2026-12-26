import numpy as np,glob,sys
fs=sorted(glob.glob(sys.argv[1]+'/q*.npz')); D=[np.load(f) for f in fs]
x=np.stack([d['logits'] for d in D]).astype(float); y=np.array([d['label'] for d in D])
x=x-x.mean(-1,keepdims=True); Q,R,_,C=x.shape
v=lambda z:z.var(1,ddof=1).sum(-1)            # q
sgn=np.array([[(-1)**bin(u&s).count('1') for s in range(8)] for u in range(8)])
F=np.einsum('us,qrsc->qruc',sgn/8,x); E=(F**2).sum(-1).mean(1)   # q,u
V0=v(x.mean(2)); one=np.stack([v(x[:,:,s]) for s in range(8)]).mean(0)
pair=np.stack([v(x[:,:,[s,s^7]].mean(2)) for s in range(4)]).mean(0)
est=dict(single=one,iid4=one/4,pairs4=pair/2,HALF=V0+E[:,3],PARITY=V0+E[:,7],ORBIT8=V0)
direct={k:v(x[:,:,i].mean(2)) for k,i in dict(HALF=[0,4,3,7],PARITY=[0,3,5,6]).items()}
rng=np.random.default_rng(0);B=rng.integers(Q,size=(10000,Q))
print('queries',Q,'starts',R)
for k,a in est.items(): print(f'{k:7s} V={a.mean():.5f}')
print('direct HALF/PARITY',{k:round(a.mean(),5) for k,a in direct.items()})
print('contrast energies x1e3',{n:round(1e3*E[:,u].mean(),2) for n,u in dict(A=4,B=2,C=1,AB=6,AC=5,BC=3,ABC=7).items()})
for b in ['iid4','pairs4','HALF']:
    p,h=est['PARITY'],est[b]; r=1-p[B].mean(1)/h[B].mean(1)
    print(f'PARITY reduction vs {b}: {100*(1-p.mean()/h.mean()):.1f}%  95% [{100*np.quantile(r,.025):.1f}, {100*np.quantile(r,.975):.1f}]')
for k,i in dict(single=None,HALF=[0,4,3,7],PARITY=[0,3,5,6]).items():
    z=x if i is None else x[:,:,i].mean(2,keepdims=True)
    print(k,'acc %.3f'%(z.argmax(-1)==y[:,None,None]).mean(), 'pred-B rate %.3f'%z.argmax(-1).mean())
print('true positive-label rate',y.mean())
