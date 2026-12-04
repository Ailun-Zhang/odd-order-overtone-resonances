"""Independent angular moments, recoil and axial flux, and spectrum break tests.
Parent harmonics are normalized in ordinary dOmega. A Jacobi collocation
calculation (no inherited spectrum files) gives their coefficients. The charged
gap is checked both with local Casimirs and a two-connection leading determinant.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from parent import HERE,np
from scipy import special,linalg,stats
import csv

def angular(s,m,l,c,n):
    # Factoring the endpoint powers leaves a Jacobi-polynomial basis.
    L0=max(abs(m),abs(s))
    a,b=abs(m+s),abs(m-s)
    u,wt=special.roots_jacobi(n+8,a,b)
    P=np.array([special.eval_jacobi(k,a,b,u) for k in range(n)])
    norm=np.sqrt((P*P)@wt)
    P=P/norm[:,None]
    L=L0+np.arange(n)
    mat=np.diag(L*(L+1)-s*(s+1))+(P*(wt*(2*s*c*u-c*c*u*u)))@P.T
    vals,vec=linalg.eig(mat)
    i=np.argmax(abs(vec[l-L0]))
    v=vec[:,i]*np.exp(-1j*np.angle(vec[l-L0,i]))
    moments=np.array([wt@((abs(v@P)**2)*special.eval_legendre(j,u)) for j in range(9)])
    return vals[i],moments


def main():
    a0,mu=angular(-2,2,2,1.,24)
    delta=np.sqrt(4.75-a0.real)
    varpi=4-2*delta-1j
    with (HERE/"break_tests.txt").open("w") as f:
        def emit(*v): print(*v,file=f)
        emit("A22,delta22",a0,delta)
        emit("smooth Bondi moments L=0..8",mu)
        emit("Bondi coefficients eps*E_L",mu/(8*np.pi))
        emit("ratio Pz/E for single H-, equatorially reflected H+, equal-power pair",
              mu[1],-mu[1],0.)
        emit("normed quadrupole for same three mixtures",mu[2],mu[2],mu[2])
        emit("ell, neutral highest y coefficient, static powers, Wronskian W/z^2")
        for l in range(2,9):
            emit(l,special.poch(l+3,l-2)/special.poch(2,l-2),l+2,1-l,-(2*l+1))
        emit("charged Casimir imaginary gap lower bound",2*delta)
        emit("m4: l A d^2 |feedback| lower bound of |1-feedback*phase|")
        for l in range(4,9):
            A=angular(-2,4,l,2.,24)[0].real
            d2=28-2.25-A
            if d2>0:
                d=np.sqrt(d2); lg=special.loggamma
                logratio=-np.pi*d
                for q in (-2,2):
                    logratio+=(lg(.5+q-4j-1j*d)-lg(.5+q-4j+1j*d)).real
                z=.5+1j*(4-d-varpi)
                fb=np.exp(logratio+(lg(z)-lg(z+2j*d)).real)
                emit(l,A,d2,fb,abs(1-fb))
            else: emit(l,A,d2,"supplementary weights")
        emit("angular cutoff 16 to 24 max moment difference",max(abs(mu-angular(-2,2,2,1.,16)[1])))
        emit("recoil Doppler time shift magnitude coefficient eps^2 |z_recoil| at l=2",
             mu[1]**2/(4*np.pi))
    with (HERE/"charges.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow("eps gamma wreal Q_M E1 E2 E4 Jminus2M pred_epsH2 pred_epsH4".split())
        for path in sorted(HERE.glob("neutral_3_*.csv")):
            with path.open() as data:
                row=next(csv.DictReader(data))
            e=float(row["eps"]); gamma=float(row["gamma"]); w=float(row["w_re"])-1j*gamma
            _,mom=angular(-2,2,2,np.sqrt(1-e*e)*w,22)
            Q=abs(w)**2/(32*np.pi*gamma)
            def memory(l):
                return -16*np.pi*np.exp((special.gammaln(l-1)-special.gammaln(l+3))/2)*np.sqrt(
                    (2*l+1)/(4*np.pi))*mom[l]*Q*e
            out.writerow((e,gamma,w.real,Q,*(mom[[1,2,4]]*Q),
                   (2*w.real/abs(w)**2-2)*Q,memory(2),memory(4)))

if __name__=="__main__":
    main()
