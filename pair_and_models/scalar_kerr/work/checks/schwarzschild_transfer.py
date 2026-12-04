'Feed the original barrier vertex through the Kerr radial solver at a=0.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from numpy.polynomial.chebyshev import chebval
from scipy.special import wrightomega

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"/"solver"))
from kerr_scalar import Solver, nodal_to_coeff
from schwarzschild import archived_values, calculate, emit, localized_profile


def main():
    out = []
    measured, ref = archived_values()
    timecheck = calculate(44, [])
    new_ref = {r["quantity"]:complex(r["re"], r["im"]) for r in timecheck if r["model"]=="physical_cubic_Y22"}
    for n in [48,72,96]:
        m = Solver(0, N=n)
        z5 = 1-m.x
        w = m.poles[1]
        rhs = -3*15/(28*np.pi)*.5**3*localized_profile(z5)*m.u0*abs(m.u0)**2
        q = m.solve_rhs(m.omega_c,rhs)
        k5 = -2j*(m.omega_c-w)
        def row(model,obs,quantity,value,reference):
            out.append(dict(degree=n,model=model,observer=obs,quantity=quantity,units="2M=1",
                            Kerr_re=value.real,Kerr_im=value.imag,TD_or_crosscheck_re=reference.real,
                            TD_or_crosscheck_im=reference.imag,relative_difference=abs(value-reference)/abs(reference)))
        for obs, xx in [("-8", -8),("8",8),("infinity",np.inf),("horizon",-np.inf)]:
            x = 1-1/(1+wrightomega(xx-1))
            pred = k5*chebval(2*x-1,nodal_to_coeff(q))
            row("barrier_localized_Y20",obs,"Keff",pred,measured[obs])
        offsets = .035*np.exp(2j*np.pi*(np.arange(28)+.13)/28)
        old_residue = np.mean([dw*m.solve_rhs(w+dw,rhs)[0] for dw in offsets])
        row("barrier_localized_Y20","infinity","Kpole", -2j*old_residue,ref)
        new_residue = np.mean([dw*m.z(w+dw) for dw in offsets])
        row("physical_cubic_Y22","infinity","Kpole", -2j*new_residue,new_ref["Kpole_TD_fit"])
        row("physical_cubic_Y22","infinity","Keff",k5*m.z(m.omega_c),new_ref["Keff_FD"])
    emit("schwarzschild_kerr_transfer.csv",out)
    for r in out[-7:]:
        print(r["model"],r["observer"],r["quantity"],r["Kerr_re"],r["Kerr_im"],r["relative_difference"])


if __name__ == "__main__":
    main()
