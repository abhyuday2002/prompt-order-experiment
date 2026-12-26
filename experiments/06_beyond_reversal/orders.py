"""All combiners act on a uniform random base permutation."""
import numpy as np
def rotations(n):
    a=np.arange(n); r=np.roll(a,n//2)
    return np.array([a,a[::-1],r,r[::-1]])
def blocks(n):
    # Three distinct balanced sign columns, at the top, middle, bottom levels.
    x=np.arange(n).reshape(2,2,-1)
    return np.stack([x.ravel(),x[:,::-1,::-1].ravel(),x[::-1,:,::-1].ravel(),x[::-1,::-1,:].ravel()])
def design(n,k):
    # Walsh signs for depth-dependent reversals of subtrees.
    assert k in [4,8,16,32]
    ind=np.arange(n)
    def order(x,d,s):
        if len(x)<=1:return list(x)
        a,b=np.array_split(x,2)
        if (s & (1+d%(k-1))).bit_count()%2:a,b=b,a
        return order(a,d+1,s)+order(b,d+1,s)
    return np.array([order(ind,0,s) for s in range(k)])
def cube(n,h=3):
    """Switch binary digits of the block index and optionally reverse inside each block."""
    a=np.arange(n).reshape((2,)*(h-1)+(-1,))
    return np.stack([np.flip(a,axis=tuple(j for j in range(h) if (s>>j)&1)).ravel() for s in range(2**h)])
def parity(n,h=3):
    return cube(n,h)[[i for i in range(1<<h) if i.bit_count()%2==0]]
