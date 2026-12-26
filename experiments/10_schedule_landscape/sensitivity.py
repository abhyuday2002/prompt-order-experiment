"""Exploratory: pooled PARITY/Recursive/HALF comparisons with single cells left out, 97.5% intervals, and energy shares."""
import sys; sys.path.insert(0,'.')
from analyze import *
rng=np.random.default_rng(3); L={};B={};EE={}
for c in CELLS:
    fs=sorted((HERE/'results'/c).glob('s*.npz'))
    if not fs: continue
    x=np.concatenate([np.load(f)['logits'] for f in fs]).astype(float); V,E=energies(x); Q=len(V); EE[c]=E.mean(0)[1:]
    I=rng.integers(Q,size=(4000,Q)); w=np.stack([np.bincount(i,minlength=Q) for i in I])/Q; m=w@np.concatenate([V[:,None],E],1)
    L[c]=np.log(variances(V.mean(),E.mean(0))); B[c]=np.log(variances(m[:,0],m[:,1:]))
p,r,h=[AT[k] for k in ('PARITY','Recursive','HALF')]
def pool(cs,a,b): 
    z=np.mean([B[c][:,a]-B[c][:,b] for c in cs],0); q=lambda t:100*(1-np.exp(t)); return '%.1f [%.1f, %.1f]'%(q(np.mean([L[c][a]-L[c][b] for c in cs])),q(np.quantile(z,.9875)),q(np.quantile(z,.0125)))
al=list(L)
for n,cs in [('all',al),('no q05-trec',[c for c in al if c!='q05-trec']),('no q15-trec',[c for c in al if c!='q15-trec']),('no either',[c for c in al if c not in('q05-trec','q15-trec')]),('no s03-subj',[c for c in al if c!='s03-subj']),('no s03-sst2',[c for c in al if c!='s03-sst2'])]:
    print(n,'PvR',pool(cs,p,r),'PvH',pool(cs,p,h),'RvH',pool(cs,r,h))
odd=[u for u in range(1,16) if u.bit_count()%2]
for c in al: print(c,'share of energy in odd-weight (reversal-antisymmetric) contrasts %.2f'%(EE[c][[u-1 for u in odd]].sum()/EE[c].sum()),'PvH %.1f'%(100*(1-np.exp(L[c][p]-L[c][h]))),'ranks H P R',[int((L[c][:35]<L[c][j]).sum())+1 for j in (h,p,r)],'spread worst/best %.2f'%np.exp(L[c][:35].max()-L[c][:35].min()))
