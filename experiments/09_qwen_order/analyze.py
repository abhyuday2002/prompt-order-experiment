"""python analyze.py          summarize finished cells
python analyze.py --test   check the estimators on a synthetic scorer"""
import json, sys
from pathlib import Path
import numpy as np
from study import CELLS, HERE, positions
HALF,PARITY=[0,1,6,7],[0,3,5,6]; NAMES=dict(A=1,B=2,C=4,AB=3,AC=5,BC=6,ABC=7)

def estimates(x):
    """x: query, start, order, label. Returns per-query variance estimates."""
    x=x-x.mean(-1,keepdims=True); c=x[:,:,:8]; v=lambda z:z.var(1,ddof=1).sum(-1)
    sign=np.array([[(-1)**(u&s).bit_count() for s in range(8)] for u in range(8)])
    E=(np.einsum('us,qrsl->qrul',sign/8,c)**2).sum(-1).mean(1); V0=v(c.mean(2))
    one=np.mean([v(c[:,:,s]) for s in range(8)],0); pair=np.mean([v(c[:,:,[s,7-s]].mean(2)) for s in range(4)],0)
    e=dict(single=one,random4=one/4,pairs4=pair/2,half=V0+E[:,6],parity=V0+E[:,7],all8=V0,
           half_direct=v(c[:,:,HALF].mean(2)),parity_direct=v(c[:,:,PARITY].mean(2)))
    if x.shape[2]==11: e['recursive_direct']=v(x[:,:,[0,8,9,10]].mean(2))
    return e,E

def test():
    r=np.random.default_rng(1)
    for n in (8,16):
        P=positions(n); W=r.normal(size=(n,n,n)); G=r.normal(size=(n,n))     # random triple and position effects
        def f(o):
            z=np.zeros(o.shape[:-1])
            for d in range(n-2): z+=W[o[...,d],o[...,d+1],o[...,d+2]]
            return z/3+G[o,np.arange(n)].sum(-1)
        base=r.random((60000,2,n)).argsort(-1); s=f(base[...,P]); e,_=estimates(np.stack([s/2,-s/2],-1))
        k={i:a.mean() for i,a in e.items()}
        ref=f(r.random((60000,4,n)).argsort(-1)); k['true4']=ref.mean(1).var()/2
        a=r.random((60000,2,n)).argsort(-1); k['truepairs']=np.concatenate([f(a),f(a[...,::-1])],1).mean(1).var()/2
        for u,w in [('half','half_direct'),('parity','parity_direct'),('random4','true4'),('pairs4','truepairs')]:
            assert abs(k[u]/k[w]-1)<.03,(n,u,k[u],k[w])
    print('Estimator checks passed.')

def main():
    rng=np.random.default_rng(7); lines=[]; say=lambda s:(print(s),lines.append(s))
    for cell,(name,shots,total) in CELLS.items():
        fs=sorted((HERE/'results'/cell).glob('q*.npz'))
        if len(fs)<total: print(cell,"incomplete, skipped"); continue
        D=[np.load(f) for f in fs]; x=np.stack([d['logits'] for d in D]).astype(float); y=np.array([int(d['label']) for d in D])
        Q=len(y); B=rng.integers(Q,size=(10000,Q)); e,E=estimates(x)
        say(f"\n## {cell}: {name.split('/')[-1]}, {shots} demonstrations, {Q}/{total} queries"+('' if Q==total else ' UNFINISHED'))
        say('V x1000: '+', '.join(f'{k} {1e3*v.mean():.2f}' for k,v in e.items()))
        say('Contrast energy x1000: '+', '.join(f'{k} {1e3*E[:,u].mean():.2f}' for k,u in NAMES.items()))
        def red(p,h,lab,level=95):
            b=100*(1-e[p][B].mean(1)/e[h][B].mean(1)); lo,hi=np.quantile(b,[.5-level/200,.5+level/200])
            say(f'{lab}: {100*(1-e[p].mean()/e[h].mean()):.1f}% [{lo:.1f}, {hi:.1f}] ({level}%)')
        red('parity','half',('PRIMARY ' if shots==8 else '')+'PARITY vs HALF',97.5 if shots==8 else 95)
        red('parity','random4','PARITY vs four random'); red('parity','pairs4','PARITY vs two reversal pairs')
        red('parity_direct','half_direct','PARITY vs HALF, direct estimate')
        if shots>8: red('parity_direct','recursive_direct','PARITY vs Recursive, direct estimate')
        ac,di={},{}
        S=dict(single=[[s] for s in range(8)],half=[HALF],parity=[PARITY],all8=[list(range(8))])
        if shots>8: S['recursive']=[[0,8,9,10]]
        for k,sets in S.items():
            h=np.stack([x[:,:,s].mean(2).argmax(-1) for s in sets],-1)
            ac[k]=100*(h==y[:,None,None]).mean((1,2)); di[k]=100*(h[:,0]!=h[:,1]).mean(-1)
        say('Accuracy %: '+', '.join(f'{k} {v.mean():.2f}' for k,v in ac.items())); say('Disagreement %: '+', '.join(f'{k} {v.mean():.2f}' for k,v in di.items()))
        for lab,d in [('Accuracy',ac),('Disagreement',di)]:
            z=d['parity']-d['half']; lo,hi=np.quantile(z[B].mean(1),[.025,.975]); say(f'{lab} PARITY minus HALF: {z.mean():+.2f} points [{lo:.2f}, {hi:.2f}] (95%)')
    (HERE/'summary.txt').write_text('\n'.join(lines).strip()+'\n')
if __name__=='__main__': test() if '--test' in sys.argv else main()
