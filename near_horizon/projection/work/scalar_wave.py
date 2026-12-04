'First-order wave-map residue in the circular polarization of the derivative vertex.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
import sys
import mpmath as mp
from radial import WORK,TRACKS,Rung
sys.path.insert(0,str((_RELEASE_ROOT / 'near_horizon/overlaps')/"work"/"derivative"))
from wave_map import MatchedWaveMap, FullWaveMap, angular_grid, angular
from scalar_match import far_primitive,linear_data,inner
from scalar_inner import beta_result
import numpy as np


def angular_wave(c0,c1):
    mu,wt,b,db = angular_grid(2)
    v = angular(2,c0)[1]
    p,pth = v@b,v@db
    left = angular(2,c1)[1]@b
    si = np.sqrt(1-mu**2)
    arr = wt*left*p.conjugate()
    return arr@(p*p),arr@(pth*pth-(2/si-c0*si)**2*p*p)


def smooth(match):
    _,phi,_,_,conv = beta_result()
    r,one = Rung(0,0),Rung(0,1)
    p = mp.mpc(r.p)
    c,b = 1-mp.mpc(one.h),2*p
    k = -(c+b)/c
    pol = lambda a,b:mp.beta(a,b)+k*mp.beta(a+1,b)
    mom_y = pol(c+1,b-1)
    mom_u = pol(c+1,b)
    base = (phi-4*match.q0*mom_y)/match.qsigma
    nu,dnu = -1j*r.h,-1j*r.dh
    def change(y):
        z = 1+y
        ky = nu/2+2*y
        dky = dnu/2+2*(1+r.dw)*y+2*y*y
        return 2*(y*r.a-1j*ky)*(r.lin+r.log/z)-2j*dky*r.a/z
    ys = np.array([0.,1.,2.])
    _,slope,rat = np.linalg.solve(np.column_stack((1+0*ys,ys,ys/(1+ys))),change(ys))
    H = match.c0*(4+r.p*r.p)+match.cpolar
    val = complex(H*base+match.c0*(slope*mom_y+rat*mom_u))
    return val,conv*val


def run():
    match = MatchedWaveMap(2)
    print("smooth wave map, numerator and scri-converted inner tangents",smooth(match),flush=True)
    far = far_primitive(.0005,match,wave_map=True)
    with (WORK/"scalar_wave.csv").open("w",newline="") as f:
        out = csv.writer(f)
        out.writerow("eps degree ycut R_leading inner0 inner1_times_eps exterior R_prediction R_full abs_error error_over_eps leading_error_over_eps full_two_sources_relative".split())
        for e in (4e-4,1e-4,2.5e-5,6.25e-6,1.5625e-6,3.90625e-7):
            for degree in (18,26):
                d,hs,ws,amp,wp,ref = linear_data(e,degree,match)
                cuts = np.array([.55,1.])*e**(-2/3)
                proj = inner(hs,cuts,wave_map=True)
                wc = 2*ws[0]-ws[0].conjugate()
                norm = d.gap*amp[0]*abs(amp[0])**2/wp*np.exp(1j*(ws[1]-wc)*(d.rp+2*np.log(d.gap)))
                law = match.response(e)
                ref = FullWaveMap(e,2,degree).compute_vertex(law)
                full = ref["R"]
                for i,y in enumerate(cuts):
                    n0,n1 = norm*proj[:,i]*np.array([1,e])
                    ext = far(e*(1+2*y))/(amp[1]*wp)
                    pred = n0+n1+ext
                    err = abs(full-pred)
                    row = (e,degree,y,law["R"],n0,n1,ext,pred,full,err,err/e,abs(law["R"]-full)/e,
                           ref["R_two_sources_rel"])
                    out.writerow(row)
                print(e,degree,full,pred,err/e,flush=True)


if __name__ == "__main__":
    run()
