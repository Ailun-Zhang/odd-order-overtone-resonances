"""Synchronous angular weights and finite-spin supplementary quadratic tones.

Parents (ell,1,0) occur twice. The target is (2ell,2,1) on its ZDM branch.
At finite spin, n denotes the throat ladder index. The radial continued
fraction inversion index is chosen separately to improve conditioning.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy.linalg import eigvalsh
from ringdown import angular_basis, frequency


DATA = Path(__file__).resolve().parents[2]/"data"


def weight(ell, m, size):
    base, cos, cos2 = angular_basis(m, size)
    c = m/2
    eig = eigvalsh(base - 4*c*cos - c*c*cos2)[ell-max(abs(m),2)]
    return .5+np.sqrt(2.25 + eig - 7*m*m/4)


def pole(a, ell, m, n):
    e = np.sqrt((1-a)*(1+a))
    h = weight(ell, m, ell+14)
    seed = (m*a - 1j*e*(h+n))/2
    inversion = int(n+h)-1
    # Adjacent inversion, larger angular basis and radial depth.
    # Some inversions put a pole of the fraction next to the physical root.
    w = frequency(a,m,inversion,seed,3200,20,ell)
    wf = frequency(a,m,inversion+1,w,8000,28,ell)
    if abs(w-wf)>1e-9 or abs((2*wf-m*a)/e + 1j*(n+h)) > .5:
        raise ArithmeticError((a,ell,m,n,w,wf))
    return wf, abs(w-wf)


def save(filename, rows):
    with (DATA/filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows, finite = [], []
    for ell in [2,4,8,16,32]:
        parent = weight(ell, 1, ell+10)
        target = weight(2*ell, 2, 2*ell+10)
        refined = weight(2*ell, 2, 2*ell+20)
        if abs(target-refined) > 2e-11:
            raise ArithmeticError((ell,target,refined))
        dlim = abs(2*parent-(target+1))/(target+1)
        rows.append(dict(parent_ell=ell,parent_m=1,parent_n=0,target_ell=2*ell,target_m=2,
                         target_n=1,parent_h=parent,target_h=target,pole_d=dlim))
        if ell in [2,4]:
            for a in [.999,.9999,.99999]:
                w,err1 = pole(a,ell,1,0)
                wt,err2 = pole(a,2*ell,2,1)
                d = abs(2*w-wt)/(-wt.imag)
                finite.append(dict(chi=a,parent_ell=ell,parent_m=1,parent_zdm_n=0,
                                   parent_re=w.real,parent_im=w.imag,target_ell=2*ell,
                                   target_m=2,target_zdm_n=1,target_re=wt.real,target_im=wt.imag,
                                   delta_re=(2*w-wt).real,delta_im=(2*w-wt).imag,
                                   d=d,pole_limit=dlim,refinement_abs=max(err1,err2)))
                print(a, ell, d, dlim, max(err1,err2))
    save("selection_supplementary.csv", rows)
    save("selection_supplementary_finite.csv", finite)
    with (DATA / "selection_poles.csv").open() as stream:
        fundamentals = {float(r["chi"]): complex(float(r["re"]),float(r["im"]))
                        for r in csv.DictReader(stream) if (r["ell"],r["m"],r["n"]) == ("2","2","0")}
    mixed = []
    for a in [.999,.9999,.99999]:
        w0 = fundamentals[a]
        source = 2*w0-w0.conjugate()
        for ell in [3,4]:
            target, err = pole(a,ell,2,0)
            delta = source-target
            mixed.append(dict(chi=a,source="220^2_conj220",source_re=source.real,source_im=source.imag,
                              target_ell=ell,target_m=2,target_zdm_n=0,target_re=target.real,
                              target_im=target.imag,delta_re=delta.real,delta_im=delta.imag,
                              d=abs(delta)/(-target.imag),target_refinement_abs=err))
    save("selection_cross_ell.csv", mixed)


if __name__ == "__main__":
    main()

