"""Test the angular leverage of h32 using the published cubic angular ratios."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from threadpoolctl import threadpool_limits

from fit_0305 import (DATA, R2, R4, CHANNELS, REF, DT, Design, auxiliary, calibration,
                      divided, exp, fields, fit, modes, quad_weights)
from leaver import angular_basis, solve

sys.dont_write_bytecode = True
sys.path.insert(0,str(R4/"work"/"angular"))
from angular_test import table_values


@lru_cache(None)
def angular(ell, c):
    """Spherical projections of the l spheroidal harmonic, normalized in its parent l."""
    def ratios(lmax):
        diag, x, x2 = angular_basis(2,lmax)
        values, vectors = np.linalg.eig(diag-4*c*x-c*c*x2)
        col = np.argsort(values.real)[ell-2]
        return vectors[:2,col]/vectors[ell-2,col]
    p = ratios(16)
    np.testing.assert_allclose(p,ratios(21),rtol=2e-10,atol=2e-12)
    return p


@lru_cache(None)
def other_modes(chi):
    tracks = []
    for ell,maxn in ((3,3),(4,1)):
        for n in range(maxn+1):
            tab = pd.read_csv(R2/"data"/f"qnm_{ell}2{n}.csv")
            near = tab.iloc[np.argmin(abs(tab.chi-chi))]
            w,_ = solve(ell,2,n,chi,complex(near.Re,near.Im),N=2200)
            tracks.append((ell,n,w,angular(ell,chi*w)))
    # Extend the 32 family by two adjacent damping roots. Their Schwarzschild
    # seeds are extrapolations from the archived n=2,3 roots, refined individually.
    start = []
    for n in [2,3]:
        tab = pd.read_csv(R2/"data"/f"qnm_32{n}.csv")
        row = tab[tab.chi==0].iloc[0]
        start.append(complex(row.Re,row.Im))
    for n in [4,5]:
        seed = 2*start[-1]-start[-2]
        root0,A = solve(3,2,n,0,seed,N=3600)
        assert -.35 < (root0-start[-1]).imag < -.12
        start.append(root0)
        w=root0
        for spin in np.linspace(0,chi,60)[1:]:
            new,A=solve(3,2,n,spin,w,A,N=2200)
            assert abs(new-w)<.035
            w=new
        deep,_=solve(3,2,n,chi,w+1e-6,A,N=4400,rinv=n+1)
        assert abs(deep-w)<1e-9
        tracks.append((3,n,deep,angular(3,chi*deep)))
    wm = auxiliary(chi)[-1]
    tracks.append((2,-1,wm,angular(2,chi*wm)))
    return tracks


def stack(p,x):
    return np.concatenate((p[0]*x,p[1]*x))


def run_variant(name):
    s = np.load(DATA/f"analysis_0305_{name}.npz")
    nfile = np.load(DATA/"waveforms"/f"0305_{name}.npz")
    mf,chi,rot = float(s["mf"]),float(s["chi"]),complex(s["phase_to_ky"])
    ws = modes(chi)
    pp = [angular(2,chi*w) for w in ws]
    om = other_modes(chi)
    a,b,z = calibration()
    ztab = table_values()
    h32_spline = CubicSpline(nfile["t"],nfile["h32"],extrapolate=False)
    late = np.arange(450,1001)*DT
    tau_late = (late-45)/mf
    const = Design([np.ones_like(late)]+[exp(w,tau_late) for w in (ws[0],ws[1],*auxiliary(chi))],
                   quad_weights(len(late))).coeff(h32_spline(late))[0]
    grid = s["t_M"]
    h22 = s["h_native"]
    h32 = h32_spline(grid+float(s["corrected_peak_minus_native_M"]))-const
    results = []
    for t0 in range(21):
        keep = (grid>=t0)&(grid<=80)
        y = np.r_[h22[keep],h32[keep]]
        ts = (grid[keep]-t0)/mf
        q = quad_weights(len(ts))
        q2 = np.tile(q,2)
        u = [exp(w,ts) for w in ws]
        l22 = [stack(p,v) for p,v in zip(pp,u)]
        nuisance = [(ell,n,stack(p,exp(w,ts))) for ell,n,w,p in om]
        # A data-shaped zero-drive truth with eight 22 modes, six 32 modes, two
        # 42 modes, and the mirror, re-estimated on each measurement interval.
        truth_basis = Design(l22+[col for _,_,col in nuisance],q2)
        pure = truth_basis.X@truth_basis.coeff(y)
        par = np.array([a,b])/rot*exp(ws[:2],(t0-REF)/mf)
        resp, fixed, drives = {},{},{}
        for key,n in CHANNELS.items():
            i,j,k = [int(key[q]) for q in (0,1,3)]
            wc = ws[i]+ws[j]-ws[k].conjugate()
            d = 1j*(wc-ws[n])
            pc = np.array([1,ztab[key][1]/ztab[key][0]])
            # C v pc and -D C R differ by a free spheroidal pole, also in h32.
            resp[key] = stack(pp[n],divided(ts,ws[n],wc)) + stack(pp[n]-pc,exp(wc,ts)/d)
            fixed[key] = -d*z[key]*par[i]*par[j]*par[k].conjugate()
            drives[key] = wc
        wc = drives["00c0"]
        dd = 1j*(wc-ws[1])
        abscol = stack(pp[1],divided(ts,ws[1],wc)) + stack(pp[1]-pp[0],exp(wc,ts)/dd)
        rr = resp["00c0"]
        for N in range(3,8):
            fixed_others = sum(fixed[ch]*resp[ch] for ch,n in CHANNELS.items() if ch!="00c0" and n<=N)
            for label,n32,n42,k0,otherc,absorb,weight32 in [
                ("j",3,0,True,False,False,1),("j_noK0",3,0,False,False,False,1),
                ("j_others",3,0,True,True,False,1),("j_abs",3,0,True,True,True,1),
                ("j_short32",2,0,True,True,False,1),("j_long42",3,1,True,True,False,1),
                ("j_half32",3,0,True,True,False,.5),
                ("j_4ov32",4,1,True,True,False,1),("j_5ov32",5,1,True,True,False,1),
            ]:
                wfit = np.r_[q,q*weight32]
                mix = [col for ell,n,col in nuisance if ell==2 or n<=({3:n32,4:n42}[ell])]
                x = l22[:N+1]+mix+([stack(pp[0],ts*u[0])] if k0 else [])
                if absorb:
                    x.append(abscol)
                base = Design(x,wfit)
                full = Design(x+[rr],wfit)
                block = fixed_others if otherc else 0
                afit = fit(base,y,block,q2)
                bfit = fit(base,y,block+fixed["00c0"]*rr,q2)
                free = fit(full,y,block,q2)
                # Half-distance of unit vectors for each harmonic, no maximization.
                def mm(z,select):
                    d0,h0 = q*y[select],q*z[select]
                    return .5*np.linalg.norm(d0/np.linalg.norm(d0)-h0/np.linalg.norm(h0))**2
                toref = rot*exp(wc,(REF-t0)/mf)
                injected_null = full.coeff(pure)[-1]
                injected_on = full.coeff(pure+fixed["00c0"]*rr)[-1]
                perp = rr-base.X@base.coeff(rr)
                row = dict(variant=name,t0_M=t0,N=N,model=label,
                           **fields("K1_ref_ky",free.c[-1]*toref),
                           **fields("K1_local_ky",free.c[-1]*rot),
                           **fields("Kpred_ref_ky",fixed["00c0"]*toref),rank=full.rank,
                           **fields("linear_truth_null_K1_ref_ky",injected_null*toref),
                           paired_gain_error=abs((injected_on-injected_null)/fixed["00c0"]-1),
                           ncols=full.X.shape[1],cond_norm=full.cond,
                           visible_h_rel=abs(fixed["00c0"])*np.linalg.norm(wfit*perp)/np.linalg.norm(wfit*y))
                if absorb:
                    row.update(**fields("Kabs_ref_ky",free.c[-2]*toref))
                for fitlabel,sol in (("null",afit),("pred",bfit),("free",free)):
                    row[f"mm22_{fitlabel}"] = mm(sol.model,slice(0,len(ts)))
                    row[f"mm32_{fitlabel}"] = mm(sol.model,slice(len(ts),None))
                results.append(row)
    return results


def main():
    names = sys.argv[1:] or ["Lev6_R0267","Lev5_R0267","Lev6_R0433","Lev6_N2","Lev5_N2","Lev6_N3"]
    allrows = []
    for name in names:
        allrows.extend(run_variant(name))
    pd.DataFrame(allrows).to_csv(DATA/"joint_0305.csv",index=False)
    print(f"{len(allrows)} angular fits")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
