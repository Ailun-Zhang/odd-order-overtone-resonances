"""Check two supplementary Leaver poles with the full two-sided MST connection.

Arbitrary angular rank is handled by a complex-symmetric Schur complement.
For supplementary weights K_nu/K_{-nu-1} has a large power prefactor.
Dividing it out before root finding keeps the limiting system well scaled.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
from mpmath import mp

WORK = Path(__file__).resolve().parents[1]
sys.path.append(str(WORK / "zdm"))
from mst_check import connection, mst_terms


@lru_cache(maxsize=12)
def bands(m, cutoff, digits):
    s = -2
    lo = max(abs(s), abs(m))
    js = list(range(lo, lo+cutoff+1))
    cmat = mp.matrix(len(js))
    for j,ell in enumerate(js):
        cmat[j,j] = mp.mpf(-m*s)/(ell*(ell+1))
        if j:
            val = mp.sqrt(mp.mpf((ell*ell-s*s)*(ell*ell-m*m))/(4*ell*ell-1))/ell
            cmat[j-1,j]=cmat[j,j-1]=val
    return (mp.diag([ell*(ell+1)-s*(s+1) for ell in js[:-1]]),
            cmat[:cutoff,:cutoff], (cmat*cmat)[:cutoff,:cutoff])


def eigenfunction(ell, m, cutoff):
    lo = max(2, abs(m))
    t = ell-lo
    others = [j for j in range(cutoff) if j != t]
    base,cos,cos2=bands(m,cutoff,mp.dps)

    def eigen(c, ignored_m, ignored_size):
        mat=base-4*c*cos-c*c*cos2
        col=mp.matrix([mat[j,t] for j in others])
        block=mp.matrix([[mat[i,j] for j in others] for i in others])
        lam=mat[t,t]
        eye=mp.eye(cutoff-1)
        for _ in range(8):
            v=mp.lu_solve(block-lam*eye,col)
            update=(mat[t,t]-lam-(col.T*v)[0])/(1+(v.T*v)[0])
            lam+=update
            if abs(update)<mp.mpf(10)**(5-mp.dps):
                return lam
        raise ArithmeticError("angular Newton iteration")

    return eigen


def check(row, target):
    # The finite-spin Leaver data use the nearest binary64 spin. Near extremality
    # its last bit shifts these frequencies by several times 1e-14.
    a=mp.mpf(float(row["chi"]))
    eps=mp.sqrt((1-a)*(1+a))
    prefix="target" if target else "parent"
    m=int(row[prefix+"_m"])
    ell=int(row[prefix+"_ell"])
    n=int(row[prefix+"_zdm_n"])
    seed=mp.mpc(row[prefix+"_re"],row[prefix+"_im"])
    seed_tau=(2*seed-m*a)/eps
    out=[]
    for size,cutoff in [(10,14),(16,19)]:
        angular=eigenfunction(ell,m,cutoff)
        def eq(nu,tau):
            u=m*a+eps*tau
            secular,P,Q=mst_terms(nu,tau,eps,a,m,size,angular_eval=angular)
            k=connection(nu,tau,u,eps,P,Q)
            kb=connection(-nu-1,tau,u,eps,Q,P)
            xi=-2-mp.j*u
            mix=mp.j*mp.exp(-mp.j*mp.pi*nu)*mp.sinpi(nu-xi)/mp.sinpi(nu+xi)
            return secular, (2*u*eps)**(2*nu+1)*(k/kb-mix)
        v,tau=mp.findroot(eq,(mp.j*seed_tau-1-n+mp.mpf("1e-7"),seed_tau),
                          tol=mp.mpf("1e-48"),maxsteps=20)
        out.append((m*a+eps*tau)/2)
    err=abs(out[-1]-seed)
    ref=abs(out[-1]-out[0])
    if err>mp.mpf("3e-15") or ref>mp.mpf("3e-15"):
        raise ArithmeticError((ell,m,mp.nstr(err,8),mp.nstr(ref,8)))
    return out[-1],err,ref


if __name__=="__main__":
    with (WORK.parent/"data"/"selection_supplementary_finite.csv").open() as f:
        selected=next(r for r in csv.DictReader(f) if r["chi"]=="0.99999" and r["parent_ell"]=="4")
    mp.dps=70
    z=[]
    for target in [False,True]:
        w, err, ref=check(selected,target)
        print("target" if target else "parent","omega",mp.nstr(w,25),
              "Leaver difference",mp.nstr(err,5),"MST refinement",mp.nstr(ref,5),flush=True)
        z.append(w)
    print("relative gap",mp.nstr(abs(2*z[0]-z[1])/(-z[1].imag),20))

