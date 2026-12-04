"""Mixed derivatives of the lower-index Einstein tensor by subset convolution.
All array products are pointwise in polar angle. Work with the all-lower
Riemann tensor to avoid differentiating the inverse or the Christoffel symbols.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


def subsets(mask):
    sub = mask
    while sub:
        yield sub
        sub = (sub-1) & mask
    yield 0


def einstein(bg, *fields):
    jets = {0:bg, **{1<<i:f for i,f in enumerate(fields)}}
    metrics = {k:f[0] for k,f in jets.items()}
    inverse, lower, upper = {}, {}, {}
    dd, riemann, ricci, scalar, ein = {}, {}, {}, {}, {}
    for k, (_, d, hess) in jets.items():
        lower[k] = (d.swapaxes(1,2)+d.transpose(0,2,3,1)-d)/2
        f = hess.transpose(0,3,1,2,4)    # f_abcd = d_b d_c g_ad
        f = (f-f.swapaxes(1,2))/2
        dd[k] = f-f.swapaxes(3,4)
    for k in range(1<<len(fields)):
        splits = tuple((i,k^i) for i in subsets(k))
        if k==0:
            inverse[k] = np.linalg.inv(metrics[0])
        else:
            inverse[k] = -inverse[0] @ sum(metrics[i] @ inverse[j]
                                           for i,j in splits if i and i in metrics)
        upper[k] = sum(np.einsum("nrm,nmbc->nrbc",inverse[i],lower[j])
                       for i,j in splits if j in lower)
        quad = sum(np.einsum("nmad,nmbc->nabcd",lower[i],upper[j])
                   for i,j in splits if i in lower)
        riemann[k] = dd.get(k,0) + quad-quad.swapaxes(3,4)
        ricci[k] = sum(np.einsum("nac,nabcd->nbd",inverse[i],riemann[j])
                       for i,j in splits)
        scalar[k] = sum(np.einsum("nab,nab->n",inverse[i],ricci[j])
                        for i,j in splits)
        ein[k] = ricci[k] - sum(metrics[i]*scalar[j][:,None,None]
                                 for i,j in splits if i in metrics)/2
    return ein


def contractions(bg, nodes, weights, radius):
    gi=np.linalg.inv(bg[0])
    k=np.array([1.,-(radius+1),0.,2.])
    wgt=2*np.pi*weights*2*(1+nodes**2)
    def raised(g):
        return gi @ g @ gi
    def hat(g):
        return raised(g)-np.einsum("nij,nij->n",gi,g)[:,None,None]*gi/2
    def pair(mat,t):
        return wgt @ np.einsum("na,nab,b->n",mat[:,1],t,k)
    def flux(t):
        return pair(gi,t)
    def term(g,t):
        return pair(hat(g),t)
    def loc(g,t):
        return term(g,t)+k[1]/2*(wgt@np.einsum("nab,nab->n",raised(g),t))
    def axial(t):
        return wgt @ np.einsum("na,na->n",gi[:,1],t[:,:,3])
    return flux,term,loc,axial

