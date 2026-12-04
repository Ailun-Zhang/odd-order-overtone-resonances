"""One fixed freeze prescription for the Schwarzschild 22 Einstein source.

U_reg = U_raw + sum_j c_j r^j - k sigma/(1-sigma). Coefficients at infinity are
the divergent and constant parts of the physical Lie shift to the Bondi frame.
The horizon coefficient is inferred independently from a Cauchy integral.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


from pathlib import Path
from functools import lru_cache
import csv
import numpy as np
from numpy.polynomial import polynomial as pol
from phase_source import coefficients, ring
from coupled_metric import DRIVE, DATA


def records(filename):
    with (DATA/filename).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def parameters():
    rows=records("einstein_bondi_counterterm.csv")
    c={-int(a["power_of_inverse_r"]):complex(float(a["re"]),float(a["im"]))
       for a in rows if a["term"]=="ADD_to_factored_master"}
    contact=next(complex(float(a["re"]),float(a["im"])) for a in rows
                 if a["term"]=="ADD_to_Bondi_master_before_sqrt6")
    row=next(a for a in records("raw_horizon_laurent.csv")
             if int(a["power"])==-2 and abs(float(a["radius"])-.13)<1e-8)
    k=complex(float(row["re"]),float(row["im"]))/(1+4j*DRIVE)
    return c,contact,k


def apply_pencil(sig,g,gp,gpp,w=DRIVE):
    """Apply L to g with derivatives in sigma. No denominator-clearing weight."""
    p=sig**2*(1-sig)
    pot=(6+3*sig+2.25*sig**2+.5625*sig**3)/(1+.75*sig)**2
    return (p*gpp+(2*sig-3*sig**2-4j*w*(1-2*sig**2))*gp+
            (8j*w*sig+16*w*w*(1+sig)-pot)*g)


def counter_source(sig, *, scri=True, horizon=True):
    c,_,k=parameters()
    sig=np.asarray(sig)
    out=np.zeros_like(sig,dtype=complex)
    if scri:
        for j,v in c.items():
            v=v*(2/sig)**j
            out+=apply_pencil(sig,v,-j*v/sig,j*(j+1)*v/sig**2)
    if horizon:
        y=1-sig
        out+=apply_pencil(sig,-k*sig/y,-k/y**2,-2*k/y**3)
    return out


def regular_on_grid(grid,angular=10):
    """Source at interior points of a sufficiently oversampled grid (exclude regular singular endpoints)."""
    return coefficients(grid,angular)[0]+counter_source(1-grid.y)


@lru_cache(None)
def horizon_series(radius=.23,n=80,angular=10,terms=20):
    g=ring(0.,radius,n)
    s=regular_on_grid(g,angular)
    return np.fft.fft(s)[:terms]/(n*radius**np.arange(terms))


def scri_series(sig,terms=None):
    rows=records("einstein_scri_source.csv")
    c=[complex(float(a["sigma_re"]),float(a["sigma_im"])) for a in rows]
    return pol.polyval(np.asarray(sig),c[:11 if terms is None else terms])+counter_source(sig,scri=False)


def cauchy_value(y,angular=10,points=28,step=.27):
    """Average a local complex circle after differentiating on the same circle."""
    radius=step*min(abs(y),abs(1-y),1-abs(y))
    if radius<=1e-8:
        raise ValueError("Use an endpoint expansion here")
    g=ring(y,radius,points)
    return np.mean(regular_on_grid(g,angular))


if __name__=="__main__":
    print("contact/k",parameters()[1:])
    print("scri endpoint",scri_series(0), "horizon endpoint",horizon_series()[0])
    for sigma in (.99,.93,.75,.5,.1,.05,.025,.015,.008):
        full=cauchy_value(1-sigma)
        at_end=scri_series(sigma) if sigma<.1 else pol.polyval(1-sigma,horizon_series())
        print(sigma,full,"endpoint comparison",abs(full-at_end))
