"""Small-gain time-shift filters for waveform fits near a linear overtone.

Fit suppression of the nonoscillatory continuum with a unit target response.
Bound the amplification of data noise by regularizing the shift coefficients.
"""
from functools import lru_cache
import numpy as np
from scipy import linalg
from ringdown_fit import spectrum


@lru_cache(maxsize=256)
def weights(w,ell,h,d,ridge):
    # Equal Chebyshev weights on the entire real shift spectrum [0,1].
    x=.5*(1+np.cos((np.arange(256)+.5)*np.pi/256))
    j=np.arange(d+1)
    A=np.vstack((x[:,None]**j/16.,ridge*np.eye(d+1)))
    qc=np.exp(-1j*w*h)
    # An unconstrained projection of this row can be ill-conditioned. The SVD
    # gives the minimum penalized norm interpolant with P(q_target)=1.
    _,sv,vh=linalg.svd(A,full_matrices=False)
    target=qc**j@vh.T/sv
    c=vh.T@(target.conj()/sv)/np.vdot(target,target)
    return c,float(abs(x[:,None]**j@c).max()),float(np.abs(c).sum())


def apply(t,y,h,c):
    jump=round(h/(t[1]-t[0]))
    end=len(t)-(len(c)-1)*jump
    return t[:end],sum(v*y[k*jump:k*jump+end] for k,v in enumerate(c))
