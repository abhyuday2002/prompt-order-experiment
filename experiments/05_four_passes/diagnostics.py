from design import *
from math import comb
import itertools
def exact():
    for n in [4,5,6,7,8]:
        m=n//2;tri=comb(n,3);goal=comb(m,3)+comb(n-m,3)
        def count(p):return sum(a<b<c or c<b<a for a,b,c in itertools.combinations(p,3))
        assert count(list(range(m,n))+list(range(m)))==goal
        assert min(map(count,itertools.permutations(range(n))))==goal
    # Check cancellation of the coefficient of the squared step size.
    r=np.random.default_rng(123);k=r.normal(size=(8,7));g=r.random(8);v=r.normal(size=(8,3))
    z=g[:,None,None]*k[:,:,None]*v[:,None,:];a=g[:,None,None]*k[:,:,None]*k[:,None,:]
    def second(p):return -sum(a[j]@z[i] for i,j in itertools.combinations(p,2))
    target=-.5*(a.sum(0)@z.sum(0)-(a@z).sum(0))
    for _ in range(50):
        p=r.permutation(8);np.testing.assert_allclose((second(p)+second(p[::-1]))/2,target,atol=1e-11)
    print('Exact checks passed')
def job(seed):
    w=np.load(f'delta{seed}.npy')
    rows=[];n=500;I=np.arange(n)[:,None]
    for l in [32,64]:
        r=np.random.default_rng(342000+100*seed+l)
        for _ in range(10):
            i,y,q=sample(r,n,l);t=y[i==q[:,None]]
            # Same keys, labels and base orders at every shift
            u=r.random((2,n,l)).argsort(-1)
            def pair(a):
                return (score(w,i[I,a],y[I,a],q)+score(w,i[I,a[:,::-1]],y[I,a[:,::-1]],q))/2
            p=np.stack([pair(o) for o in u])
            for s in range(0,l//2+1,l//16):
                a,b=(p+np.stack([pair(np.roll(o,s,axis=1)) for o in u]))/2
                rows.append((seed,l,s/l,(comb(s,3)+comb(l-s,3))/comb(l,3),*measure(a,b,t)))
    return rows
if __name__=='__main__':
    exact()
    with Pool(5) as pool:res=pool.map(job,range(5))
    d=pd.DataFrame(sum(res,[]),columns='seed length shift collision accuracy disagree variance'.split())
    t=d.groupby(['seed','length','shift']).mean()
    t.to_csv('shifts.csv')
    print(t.groupby(['length','shift']).mean().to_string())
