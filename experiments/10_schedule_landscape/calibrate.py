"""Exploratory, designed after the results were seen. Pick a schedule per cell from n calibration queries, test on the rest."""
from analyze import *
rng=np.random.default_rng(11); T={}
for c in CELLS:
    fs=sorted((HERE/'results'/c).glob('s*.npz'))
    if fs: x=np.concatenate([np.load(f)['logits'] for f in fs]).astype(float); T[c]=energies(x)
print('Mean variance reduction (%) on held-out queries, 1000 random splits. Cells with fewer than 2n queries are skipped.')
for n in (10,20,40):
    G=[]
    for c,(V,E) in T.items():
        Q=len(V)
        if Q<2*n: continue
        g=[]
        for _ in range(1000):
            i=rng.permutation(Q); a,b=i[:n],i[n:]; j=variances(0.,E[a].mean(0))[:35].argmin(); v=variances(V[b].mean(),E[b].mean(0))
            g.append([np.log(v[j]/v[AT[k]]) for k in AT]+[np.log(v[j]/v[35]),np.log(v[j]/v[:35].min())])
        G.append(np.mean(g,0)); print(f'n={n} {c}: '+', '.join(f'vs {k} {100*(1-np.exp(z)):.1f}' for k,z in zip([*AT,'four random','held-out best'],G[-1])))
    print(f'n={n} mean of {len(G)} cells: '+', '.join(f'vs {k} {100*(1-np.exp(z)):.1f}' for k,z in zip([*AT,'four random','held-out best'],np.mean(G,0))))
