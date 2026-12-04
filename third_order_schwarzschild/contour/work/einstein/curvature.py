"""Bivariate Einstein tensor from metric values, first and second coordinate derivatives.

Arrays have axes (angular point, [derivative indices...], metric indices...). All
coefficients are ordinary powers, without factorials. No radial differencing.
"""
import numpy as np
from functools import lru_cache
from itertools import product

ORDERS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (2, 1))
ZERO = (0, 0)


@lru_cache(None)
def splits(key):
    """Every ordered pair of available nonnegative indices summing to key."""
    return [(p, tuple(k-i for k,i in zip(key,p)))
            for p in product(*(range(k+1) for k in key))]


def convolution(left, right, key, contract):
    return sum(contract(left[p], right[q]) for p, q in splits(key)
               if p in left and q in right)


def einstein(metric, orders=ORDERS):
    """Return covariant G coefficients; metric maps (p,q) to (g,dg,ddg).

    The set of requested orders must include all their lower orders, with (0,0)
    first. A zero metric coefficient can be omitted from the metric dictionary.
    """
    ZERO = orders[0]
    g = {k: v[0] for k, v in metric.items()}
    dg = {k: v[1] for k, v in metric.items()}
    ddg = {k: v[2] for k, v in metric.items()}
    inv = {ZERO: np.linalg.inv(g[ZERO])}
    c1, dc1 = {}, {}
    for k in g:
        c1[k] = (dg[k].swapaxes(1, 2) + dg[k].transpose(0, 2, 3, 1) - dg[k])/2
        dc1[k] = (ddg[k].swapaxes(2, 3) + ddg[k].transpose(0, 1, 3, 4, 2) - ddg[k])/2

    first, dinv, gamma, dgamma, ricci, scalar, result = {}, {}, {}, {}, {}, {}, {}
    for k in orders:
        if k != ZERO:
            ag = sum(inv[p] @ g[q] for p,q in splits(k) if q != ZERO and q in g)
            inv[k] = -ag @ inv[ZERO] if isinstance(ag, np.ndarray) else np.zeros_like(inv[ZERO])
        first[k] = convolution(inv, dg, k, lambda a,b: np.einsum("nae,npeb->npab",a,b))
        dinv[k] = -convolution(first,inv,k,lambda a,b: np.einsum("npae,neb->npab",a,b))
        gamma[k] = convolution(inv,c1,k,lambda a,b: np.einsum("nae,nebc->nabc",a,b))
        dgamma[k] = (convolution(dinv,c1,k,lambda a,b: np.einsum("npae,nebc->npabc",a,b))
                     + convolution(inv,dc1,k,lambda a,b: np.einsum("nae,npebc->npabc",a,b)))
        ricci[k] = (np.einsum("naabc->nbc",dgamma[k]) - np.einsum("ncaba->nbc",dgamma[k])
                    + convolution(gamma,gamma,k,lambda a,b: np.einsum("naad,ndbc->nbc",a,b)
                                  - np.einsum("nacd,ndba->nbc",a,b)))
        scalar[k] = convolution(inv,ricci,k,lambda a,b: np.einsum("nab,nab->n",a,b))
        result[k] = ricci[k] - convolution(g,scalar,k,lambda a,b: a*b[:,None,None])/2
    return result


def metric_jet(u, terms, omega=0, m=0):
    """Build one Fourier metric coefficient from separable covariant components.

    terms are (a,b,radial jet,angular jet). Each jet gives value, first, second
    ordinary derivative; angular derivative is with respect to u=cos(theta).
    Both off-diagonal entries are populated. Phase is evaluated at t=phi=0.
    """
    n = len(u)
    value = np.zeros((n,4,4),complex)
    grad = np.zeros((n,4,4,4),complex)
    hess = np.zeros((n,4,4,4,4),complex)
    for a,b,rr,yy in terms:
        for ia,ib in [(a,b)] if a==b else [(a,b),(b,a)]:
            v = rr[0]*yy[0]
            d = np.broadcast_arrays(-1j*omega*v,rr[1]*yy[0],rr[0]*yy[1],1j*m*v)
            value[:,ia,ib] += v
            for j in range(4):
                grad[:,j,ia,ib] += d[j]
                hess[:,0,j,ia,ib] += -1j*omega*d[j]
                hess[:,3,j,ia,ib] += 1j*m*d[j]
            for j,factor in [(0,-1j*omega),(3,1j*m)]:
                hess[:,1,j,ia,ib] += factor*d[1]
                hess[:,2,j,ia,ib] += factor*d[2]
            hess[:,1,1,ia,ib] += rr[2]*yy[0]
            hess[:,2,2,ia,ib] += rr[0]*yy[2]
            hess[:,1,2,ia,ib] += rr[1]*yy[1]
            hess[:,2,1,ia,ib] += rr[1]*yy[1]
    return value,grad,hess

