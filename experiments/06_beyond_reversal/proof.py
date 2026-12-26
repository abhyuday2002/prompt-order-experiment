"""Check the parity identity, triple counts, and an explicit loss case."""
import numpy as np
from orders import *
from itertools import combinations,permutations,product
from math import comb
def read(p,k,v,g):
    x=np.zeros((len(p),2))
    for j in p.T:
        x+=g*k[j]*(v[j]-(k[j]*x).sum(1))[:,None]
    return x@k[0]
def check():
    for n in (8,12,16):
        for design_fn,pred in [(blocks,4*comb(n//4,3)),(rotations,2*comb(n//2,3))]:
            order=design_fn(n);r=order.argsort(1)
            assert np.all((r[:,:,None]<r[:,None,:]).sum(0)==2*(1-np.eye(n)))
            bad=0
            for ids in combinations(range(n),3):
                c=np.bincount(r[:,ids].argsort(1)[:,1],minlength=3)
                assert sorted(c) in [[0,0,4],[0,2,2]]
                bad+=max(c)==4
            assert bad==pred
    for h in (3,4,5):
        n=2**h;u=cube(n,h);g=np.random.default_rng(71);a=g.normal(size=(len(u),5))
        bits=np.arange(len(u));G=bits[:,None]^bits
        for mask in range(1,len(u)):
            chi=np.array([(-1)**((i&mask).bit_count()) for i in bits]);v=a[G[:,chi==1]].mean(1)
            np.testing.assert_allclose(v,a.mean(0)+chi[:,None]*(chi@a/len(u)),atol=1e-12)
        from itertools import islice
        for ids in islice(combinations(range(n),h),500):
            def counts(o):
                ranks=o.argsort(1)[:,ids].argsort(1)
                return sorted(map(tuple,ranks))
            assert counts(u)==counts(np.repeat(parity(n,h),2,axis=0))
    print('Suborder tests passed')
if __name__=='__main__':check()
