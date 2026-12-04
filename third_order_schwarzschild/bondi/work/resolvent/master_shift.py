"""Local cubic master redefinition on the physical parent and its residue shift.

The scalar polar master field is constructed as sum(Psi_lm Y_lm) on S^2.
Adding c*(2M/r)*P_22[Psi1^3]/M^2 to the third-order master preserves the
physical infinity amplitude. Refreezing this addition changes the residue.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import sys
sys.dont_write_bytecode=True
import numpy as np
from numpy.polynomial import chebyshev as ch
from scipy.special import roots_legendre, sph_harm_y

from zerilli import Resolvent
from validate import save
from scan import complex_columns as cc


def main():
    p0=.37367168441804184-.0889623156889357j
    p1=.34671099687916346-.2739148752912348j
    drive=2*p0-p0.conjugate()
    mu,wt=roots_legendre(24)
    ang=2*np.pi*np.dot(wt,abs(sph_harm_y(2,2,np.arccos(mu),0.))**4)
    assert abs(ang-5/(14*np.pi))<2e-15
    rows=[]
    for N in (48,64,96,128,176):
        g=Resolvent(order=N)
        p=g.mode_coefficients(p0)
        f=ch.chebmul([.5,-.5],ch.chebmul(p,ch.chebmul(p,p.conj())))[:N+1]
        shifted=g.operator(drive)@f
        rs=g.algebraic_residue(p1,shifted)
        # Three mirror placements. Parent strains have master factor 1/sqrt(6)
        # and the outgoing polar l=2 strain multiplies the master by sqrt(6).
        scale=3*ang/6
        direct=scale*g.outgoing(drive,shifted)
        rows.append(dict(N=N,angular_integral=ang,**cc("on_shell_strain_shift",direct),
                         **cc("R1_shift_per_unit_real_c",scale*rs)))
    save("local_master_shift",rows)


if __name__=="__main__":
    main()
