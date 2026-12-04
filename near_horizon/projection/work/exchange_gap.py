'Check the *matched* homogeneous m=4 throat denominator at the binary frequency.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
from radial import WORK,Rung
import numpy as np
from scipy import linalg,special


def angular(size):
    m,s,c = 4,-2,2
    ell = np.arange(m,m+size+1,dtype=float)
    j = ell[1:]
    off = np.sqrt((j*j-m*m)*(j*j-s*s))/(j*np.sqrt(4*j*j-1))
    x = np.diag(-s*m/(ell*(ell+1)))+np.diag(off,1)+np.diag(off,-1)
    d = np.diag(ell*(ell+1)-s*(s+1))+2*s*c*x-c*c*(x@x)
    return linalg.eigvalsh(d[:-1,:-1])


def run():
    w = 4-2*Rung(-2,0).delta-1j
    with (WORK/"exchange_gap.csv").open("w",newline="") as f:
        out = csv.writer(f)
        out.writerow("basis l A delta_squared abs_feedback minimum_relative_determinant".split())
        for size in (20,32):
            for l,A in enumerate(angular(size)[:5],4):
                d2 = 7*4**2/4-1.5**2-A
                reflect = ""
                if d2>0:
                    d = np.sqrt(d2)
                    lg = special.loggamma
                    z = .5+1j*(4-d-w)
                    logc = -np.pi*d+sum((lg(.5+sign*2-4j-1j*d)-lg(.5+sign*2-4j+1j*d)).real for sign in (1,-1))
                    reflect = np.exp(logc+(lg(z)-lg(z+2j*d)).real)
                row = size,l,A,d2,reflect,abs(1-reflect) if reflect!="" else ""
                out.writerow(row)
                print(*row)


if __name__ == "__main__":
    run()
