from proof import *
p=np.array(list(permutations(range(8))))
index={tuple(x):j for j,x in enumerate(p)}
ix=np.array([[index[tuple(a[b])] for b in cube(8)] for a in p])
def ratio(k,v,q,g):
    s=read(p,k,v,g) if np.array_equal(q,k[0]) else None
    vals=s[ix]
    return [vals[:,cols].mean(1).var() for cols in [[0,1,6,7],[0,3,5,6]]]
k=np.array([[.6,-.8],[.6,.8],[0.,-1],[.6,.8],[0.,-1],[.6,.8],[.6,-.8],[.8,-.6]])
angles=np.arange(8)*.001
k=np.stack([k[:,0]*np.cos(angles)-k[:,1]*np.sin(angles),k[:,0]*np.sin(angles)+k[:,1]*np.cos(angles)],axis=1)
v=np.array([-1,-1,-1,1,-1,1,-1,-1])
for g in [.1,.5,.9,1.]:
    print(g,ratio(k,v,k[0],g))
