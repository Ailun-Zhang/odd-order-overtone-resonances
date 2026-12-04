"""RWZ raw metric masters on interior Schwarzschild radii for strain-normalized parents.

The value is divided by exp(i Omega h) by default. h=r+2*log(r/2)-2*log(y)
matches r* at infinity, y=1-2/r. Both regularized and unregularized values
include the physical m projection and identical-parent symmetry factor.
"""
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
from numpy.polynomial import polynomial as P

DATA = Path(__file__).resolve().parents[2]/"data"
W = .37367168441804184 - .08896231568893569j


@lru_cache(maxsize=4)
def channel(l,m):
    with np.load(DATA/f"quadratic_master_{l}{m}.npz") as d:
        fields={k:d[k].copy() for k in ('average','parent','omega')}
    with (DATA/"quadratic_counterterms.csv").open() as f:
        coeff=next((r for r in csv.DictReader(f)
                    if float(r['l'])==l and float(r['m'])==m),None)
    fields['p']=(complex(float(coeff['r_re']),float(coeff['r_im'])),
                 complex(float(coeff['r2_re']),float(coeff['r2_im']))) if coeff else (0.,0.)
    return fields


def factored_masters(l,m,r, *, unit_strain=True, raw=True, derivative=0):
    """Return d^k/dr^k [exp(-i Omega h) Psi^(2)] in the exterior, for k=0 or 1.

    Defaults to outgoing unit strain A_22=1. Set unit_strain=False for each
    parent outgoing Zerilli amplitude one. Real or complex radii with |y|<1
    are supported. For complex radii the analytically continued mirror
    parent is obtained from the conjugate coefficients, not the coordinates.
    """
    d=channel(l,m)
    r=np.asarray(r)
    y=1-2/r
    if np.any(np.abs(y)>=1):
        raise ValueError("interior Taylor evaluation requires |1-2/r| < 1")
    if derivative not in (0,1):
        raise ValueError("derivative must be zero or one")
    p = d['parent']; p2 = p if m else p.conj()
    def evalc(c,k=0):
        radius=float(np.max(np.abs(y)))
        if radius==0:
            count=k+1
        else:
            count=min(len(c), max(k+2, int(np.ceil((-45 - k*np.log(len(c)+1))/np.log(radius)))+k+2))
        return P.polyval(y,P.polyder(c[:count],k))*(2/r**2 if k else 1.)
    v=evalc(d['average'],derivative)
    if raw and l%2==0:
        a,b=d['p']; delta=r*(a+b*r)
        prod=evalc(p)*evalc(p2)
        if derivative:
            v-=((a+2*b*r)*prod+delta*(evalc(p,1)*evalc(p2)+evalc(p)*evalc(p2,1)))
        else:
            v-=delta*prod
    return v/(6 if unit_strain else 1)
