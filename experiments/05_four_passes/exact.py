"""Exhaustively average over random base orders on small synthetic instances."""
from itertools import permutations
import numpy as np
def compare(k,v,q,gain=1):
    n=len(k);perms=np.array(list(permutations(range(n))))
    s=np.zeros((len(perms),len(q)))
    for j in perms.T:
        s+=gain*k[j]*(v[j]-(k[j]*s).sum(1))[:,None]
    values=s@q
    count={tuple(x):j for j,x in enumerate(perms)}
    def get(f):return np.array([values[count[tuple(f(x))]] for x in perms])
    rev=(values+get(lambda x:x[::-1]))/2
    half=(get(lambda x:np.roll(x,n//2))+get(lambda x:np.roll(x,n//2)[::-1]))/2
    return np.var(rev)/2,np.var((rev+half)/2)
if __name__=='__main__':
    k=np.array([[1,0],[0,1],[.6,.8],[.8,.6]])
    a,b=compare(k,np.array([-1,1,1,1]),k[0])
    np.testing.assert_allclose([a,b],[.0109888,.02065664],atol=1e-12,rtol=0)
    print('Independent pairs',a,'Half-turn',b)
