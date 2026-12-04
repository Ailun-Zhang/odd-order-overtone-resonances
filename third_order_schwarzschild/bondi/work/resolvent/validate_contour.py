"""Cross-check the quadratic sources by independent exterior complex scaling.

Run after work/quadratic/solve_quadratic.py. The input quadratic source and
TT extraction constants are shared. Radiation boundary conditions, radial
basis, extraction at scri, and finite-radius IVP check are independent.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
from pathlib import Path
import sys
sys.dont_write_bytecode = True

import numpy as np
from numpy.polynomial import Polynomial as Poly
from numpy.polynomial.polynomial import polyval
from scipy.integrate import solve_ivp

from cut_contour import ContourResolvent
from scan import complex_columns as cc
from validate import save
from zerilli import manufactured_source, polynomial_coefficients

DATA = Path(__file__).resolve().parents[2]/"data"


def check_continuation(source, angle, N, kmax, ell, m, omega):
    a = np.exp(1j*np.deg2rad(angle))
    parity = "even" if ell % 2 == 0 else "odd"
    g = ContourResolvent(ell, parity, N, a)
    # The quadratic worker's normalized operator and forcing are each half of L.
    S = 2*polyval(1-g.sigma, source[:kmax+1])
    u = g.solve(omega, S)
    return u[0], u[-1], np.max(abs(1-g.sigma))


def read_real_reference():
    with (DATA/"quadratic_convergence.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    latest = {}
    for row in rows:
        channel = int(row["l"]), int(row["m"])
        if channel not in latest or int(row["N"])>int(latest[channel]["N"]):
            latest[channel]=row
    return latest


def real_profile(ell, omega, source, horizon, targets):
    """Integrate the independent physical-radial ODE from its continued horizon value."""
    parity = "even" if ell%2 == 0 else "odd"
    w,p,b0,b1,c0,c1,c2 = polynomial_coefficients(ell,parity)
    s = Poly([1,-1])
    W = w(s)
    A = p(s)
    B = -(b0+omega*b1)(s)
    C = (c0+omega*c1+omega**2*c2)(s)
    # Regular Frobenius start with U(0)=the complex-contour horizon value.
    # Match Taylor coefficients through y^5 before taking the first IVP step.
    rhs = np.convolve(W.coef, 2*source[:7])
    coeff = [horizon]
    for k in range(5):
        trial = Poly(coeff)
        residual = A*trial.deriv(2)+B*trial.deriv()+C*trial
        current = residual.coef[k] if k <= residual.degree() else 0.
        coeff.append((rhs[k]-current)/((k+1)*(k*A.coef[1]+B.coef[0])))
    y0 = .0005
    init = Poly(coeff)
    def deriv(y, vals):
        U,dU = vals
        return [dU, (2*W(y)*polyval(y,source)-B(y)*dU-C(y)*U)/A(y)]
    sol = solve_ivp(deriv,(y0,targets[-1]),[init(y0),init.deriv()(y0)],
                    method="DOP853",rtol=7e-13,atol=2e-14,t_eval=targets)
    if not sol.success:
        raise ArithmeticError(sol.message)
    return sol.y


def controls(omega):
    rows = []
    field = Poly([1,.2,-.2])
    W = polynomial_coefficients(2,"even")[0]
    F = manufactured_source(2,"even",omega,field)
    for angle in (85,93,100,115):
        for sign in (1,-1):
            for N in (64,96,128,176):
                g = ContourResolvent(2,"even",N,np.exp(1j*np.deg2rad(sign*angle)))
                u = g.solve(omega,lambda sigma:F(sigma)/W(sigma))
                scalar = g.outgoing(omega,g.source_rhs(1.))
                rows.append(dict(N=N,r_contour_angle_deg=sign*angle,
                                 manufactured_max_abs=float(np.max(abs(u-field(g.sigma)))),
                                 **cc("constant_source_scri",scalar)))
    return rows


def main():
    real = read_real_reference()
    convergence, endpoints, profile = [], [], []
    for ell,m in ((4,4),(2,0),(3,0),(4,0)):
        with np.load(DATA/f"quadratic_master_{ell}{m}.npz") as data:
            omega = complex(data["omega"])
            source = data["source"]
            tt0,tt1 = complex(data["tt0"]),complex(data["tt1"])
            real_plus, real_minus = data["plus"],data["minus"]
            ref = real[ell,m]
            if m:
                angles,production_angle = (30,45,60),45
            else:
                angles,production_angle = (85,93,96),93
            prod = {}
            for N in (64,96,128,176):
                for angle in angles:
                    for sign in ((1,) if m else (1,-1)):
                        for depth in (400,800,1200):
                            signed = sign*angle
                            U,H,y_abs = check_continuation(source,signed,N,depth,ell,m,omega)
                            # With the quadratic recurrence's Nollert phase
                            # convention, upper r arcs map to their minus tail.
                            label = "plus" if m or sign<0 else "minus"
                            real_h = (real_plus if label=="plus" else real_minus)[0]
                            real_z = complex(float(ref[label+"_re"]),float(ref[label+"_im"]))
                            convergence.append(dict(ell=ell,m=m,N=N,source_degree=depth,
                                                  r_contour_angle_deg=signed,max_abs_y=y_abs,
                                                  **cc("master_scri",U),**cc("master_horizon",H),
                                                  **cc("TT_strain_ratio",tt0+tt1*U),
                                                  independent_taylor_depth=ref["N"],
                                                  horizon_abs_difference=abs(H-real_h),
                                                  scri_abs_difference=abs(U-real_z)))
                            if N==176 and angle==production_angle and depth==1200:
                                prod[sign]=(U,H)
            if m:
                prod[-1]=prod[1]
            sc = .5*(prod[1][0]+prod[-1][0])
            hc = .5*(prod[1][1]+prod[-1][1])
            field = (real_plus+real_minus)/2
            targets = np.array([.05,.20,.50,.75,.88,.94,.97])
            field_ivp, derivative_ivp = real_profile(ell,omega,source[:1201],hc,targets)
            for y,ui,du in zip(targets,field_ivp,derivative_ivp):
                uref = polyval(y,field)
                dref = polyval(y,np.polynomial.polynomial.polyder(field))
                profile.append(dict(ell=ell,m=m,y=y,**cc("independent_U",ui),
                                    **cc("independent_dU_dy",du),**cc("taylor_U",uref),
                                    field_abs_difference=abs(ui-uref),
                                    dU_dy_abs_difference=abs(du-dref)))
            endpoints.append(dict(ell=ell,m=m,**cc("omega",omega),N=176,
                                  outer_abs_angle_deg=production_angle,source_degree=1200,
                                  **cc("upper_r_master",prod[1][0]),
                                  **cc("lower_r_master",prod[-1][0]),**cc("median_master",sc),
                                  **cc("upper_r_TT_strain_ratio",tt0+tt1*prod[1][0]),
                                  **cc("lower_r_TT_strain_ratio",tt0+tt1*prod[-1][0]),
                                  **cc("median_TT_strain_ratio",tt0+tt1*sc),
                                  master_jump_abs=abs(prod[1][0]-prod[-1][0]),
                                  real_profile_max_abs_difference=max(abs(field_ivp-polyval(targets,field)))))
    save("quadratic_contour_endpoints", endpoints)
    save("quadratic_contour_convergence", convergence)
    save("quadratic_contour_real_profiles",profile)
    save("cut_controls",controls(omega))
    print(f"{len(endpoints)} quadratic channels, {len(convergence)} contour comparisons, "
          f"{len(profile)} independent real-radius fields.")


if __name__ == "__main__":
    main()
