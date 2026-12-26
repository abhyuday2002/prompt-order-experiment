"""python analyze.py          write summary.txt from results/ (PROTOCOL.md)
python analyze.py --test   check the identity and schedule list on a synthetic scorer"""
import itertools, sys
import numpy as np
from study import HERE, HALF, PARITY, RECURSIVE, P, SPAN
CELLS='s03-sst2 s03-trec s03-subj q05-trec q05-subj q15-trec q15-subj s17-sst2'.split()
W=np.array([[(-1)**(u&m).bit_count() for m in range(16)] for u in range(16)])
SCHED=sorted({tuple(SPAN(a,b)) for a,b in itertools.combinations(range(1,16),2)}); assert len(SCHED)==35
DUAL=[[u for u in range(1,16) if all((u&m).bit_count()%2==0 for m in k)] for k in SCHED]
AT={n:SCHED.index(tuple(k)) for n,k in dict(HALF=HALF,PARITY=PARITY,Recursive=RECURSIVE).items()}
PAIR=[u for u in range(1,16) if u.bit_count()%2==0]                       # survive averaging with the reversal, mask 15
lab=lambda i:f"{list(SCHED[i])} (dual {DUAL[i]})"

def energies(x):
    """x: query, start, mask, label -> per-query V16 and sixteen contrast energies."""
    x=x-x.mean(-1,keepdims=True); c=np.einsum('um,qsml->qsul',W/16,x)
    return c[:,:,0].var(1,ddof=1).sum(-1),(c**2).sum(-1).mean(1)

def variances(V,E):
    """Last axis of E is u. Returns V for the 35 schedules, then four random orders and two reversal pairs."""
    s=[V+E[...,d].sum(-1) for d in DUAL]; return np.stack(s+[(V+E[...,1:].sum(-1))/4,(V+E[...,PAIR].sum(-1))/2],-1)

def test():
    r=np.random.default_rng(1); T=r.normal(size=(16,16,16)); G=r.normal(size=(16,16))
    f=lambda o:sum(T[o[...,d],o[...,d+1],o[...,d+2]] for d in range(14))/3+G[o,np.arange(16)].sum(-1)
    s=f(r.random((40000,2,16)).argsort(-1)[...,P]); x=np.stack([s/2,-s/2],-1); V,E=energies(x); v=variances(V.mean(),E.mean(0))
    for i,k in enumerate(SCHED): assert abs(v[i]/x[:,:,list(k)].mean(2).var(1,ddof=1).sum(-1).mean()-1)<.05,k
    R=f(r.random((40000,4,16)).argsort(-1)).mean(1).var()/2; a=r.random((40000,2,16)).argsort(-1)
    Q=np.concatenate([f(a),f(a[...,::-1])],1).mean(1).var()/2; assert abs(v[35]/R-1)<.05 and abs(v[36]/Q-1)<.05,(v[35:],R,Q)
    print('Analysis checks passed.')

def main():
    rng=np.random.default_rng(7); out=[]
    def say(s): print(s); out.append(s)
    ci=lambda b,l=95:tuple(np.quantile(b,[.5-l/200,.5+l/200])); red=lambda z:100*(1-np.exp(z))
    fmt=lambda pt,b,l=95:f'{red(pt):.1f}% [{red(ci(b,l)[1]):.1f}, {red(ci(b,l)[0]):.1f}] ({l}%)'
    L,B,EN,acc={}, {}, {}, {}
    for cell in CELLS:
        fs=sorted((HERE/'results'/cell).glob('s*.npz'))
        if not fs: say(f'{cell}: no data'); continue
        D=[np.load(f) for f in fs]; get=lambda k:np.concatenate([d[k] for d in D if len(d['k'])])
        x=get('logits').astype(float); y=get('label'); k=get('k'); assert len(set(k.tolist()))==len(k) and np.isfinite(x).all()
        V,E=energies(x); Q=len(V); I=rng.integers(Q,size=(10000,Q)); L[cell]=np.log(variances(V.mean(),E.mean(0)))
        M=np.concatenate([V[:,None],E],1); w=np.stack([np.bincount(i,minlength=Q) for i in I])/Q; m=w@M
        B[cell]=np.log(variances(m[:,0],m[:,1:])); EN[cell]=E.mean(0)[1:]/E.mean(0)[1:].mean()
        def ac(s):
            co={tuple(sorted(a^b for b in s)) for a in range(16)}
            return 100*np.mean([(x[:,:,list(c)].mean(2).argmax(-1)==y[:,None]).mean(1) for c in co],0)
        acc[cell]={n:ac(s) for n,s in dict(single=(0,),HALF=HALF,PARITY=PARITY,Recursive=RECURSIVE,all16=tuple(range(16))).items()}
        say(f'\n## {cell}: {Q} queries'); p=AT['PARITY']
        for n,j in [('Recursive',AT['Recursive']),('HALF',AT['HALF']),('four random',35),('two reversal pairs',36)]:
            say(f'PARITY variance reduction vs {n}: '+fmt(L[cell][p]-L[cell][j],B[cell][:,p]-B[cell][:,j]))
        say('Accuracy %: '+', '.join(f'{n} {a.mean():.2f}' for n,a in acc[cell].items()))
    C=list(L); A=np.stack([L[c] for c in C]); BB=np.stack([B[c] for c in C]); p=AT['PARITY']
    say(f'\n## Pooled over {len(C)} cells, equal weight, geometric mean ratio')
    for n in ['Recursive','HALF']:
        j=AT[n]; say(f'PRIMARY PARITY variance reduction vs {n}: '+fmt((A[:,p]-A[:,j]).mean(),(BB[:,:,p]-BB[:,:,j]).mean(0),97.5))
    for a,b in [('PARITY',35),('PARITY',36),('Recursive',35),('Recursive',36),('HALF',35),('HALF',36)]:
        j=AT[a]; say(f"{a} variance reduction vs {'four random' if b==35 else 'two reversal pairs'}: "+fmt((A[:,j]-A[:,b]).mean(),(BB[:,:,j]-BB[:,:,b]).mean(0)))
    rel=A[:,:35]-A[:,:35].mean(1,keepdims=True); o=rel.mean(0).argsort(); brel=BB[:,:,:35].mean(0); br=brel.argsort(1).argsort(1)+1
    say('\n## Ranking of the 35 schedules, mean log V relative to the 35-schedule average')
    for n,j in AT.items(): say(f'{n}: rank {list(o).index(j)+1} [{np.quantile(br[:,j],.025):.0f}, {np.quantile(br[:,j],.975):.0f}], relative V {np.exp(rel.mean(0)[j]):.3f}')
    for t,js in [('Best',o[:5]),('Worst',o[-3:])]:
        for j in js: say(f'{t}: {lab(j)} relative V {np.exp(rel.mean(0)[j]):.3f}, bootstrap rank [{np.quantile(br[:,j],.025):.0f}, {np.quantile(br[:,j],.975):.0f}]')
    say('\n## Leave one cell out: best schedule on the others, tested on the held-out cell'); d={'PARITY':[],'Recursive':[]}; bd={'PARITY':[],'Recursive':[]}
    for i,c in enumerate(C):
        j=np.delete(rel,i,0).mean(0).argmin()
        for n in d: d[n].append(A[i,j]-A[i,AT[n]]); bd[n].append(BB[i,:,j]-BB[i,:,AT[n]])
        say(f"{c}: picks {lab(j)}; reduction vs PARITY {red(d['PARITY'][-1]):.1f}%, vs Recursive {red(d['Recursive'][-1]):.1f}%")
    for n in d: say(f'Mean held-out reduction vs {n}, picks held fixed: '+fmt(np.mean(d[n]),np.mean(bd[n],0)))
    say('\n## Contrast energy relative to the mean of the fifteen'); say('cell      '+' '.join(f'{u:>5}' for u in range(1,16)))
    for c in C: say(f'{c:9} '+' '.join(f'{e:5.2f}' for e in EN[c]))
    say('mean      '+' '.join(f'{e:5.2f}' for e in np.mean([EN[c] for c in C],0)))
    say('\n## Pooled accuracy differences, points')
    for a,b in [('PARITY','Recursive'),('PARITY','HALF'),('PARITY','single'),('all16','PARITY')]:
        z=[acc[c][a]-acc[c][b] for c in C]; bs=np.mean([q[rng.integers(len(q),size=(10000,len(q)))].mean(1) for q in z],0)
        say(f'{a} minus {b}: {np.mean([q.mean() for q in z]):+.2f} [{ci(bs)[0]:.2f}, {ci(bs)[1]:.2f}] (95%)')
    (HERE/'summary.txt').write_text('\n'.join(out).strip()+'\n')
if __name__=='__main__': test() if '--test' in sys.argv else main()
