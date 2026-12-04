"""Independent scri radiation boundary at finite radius for each singular piece.

Eliminate the unknown outgoing amplitude from the local logarithmic expansion.
The outer row is Robin at finite sigma rather than a completed equation at
sigma=0. This check uses no global log profile or log-regularized field.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
from numpy.polynomial import polynomial as P
from numpy.polynomial import chebyshev as cheb
from scipy.sparse.linalg import spsolve
from solve import (Inputs, NAMES, BOUNDS, DRIVE, GRIDS, ccol, put, write,
                   constants, horizon_counter_source, apply_pencil, read_table)


def prod_co(values, degree):
    return values[degree] if 0 <= degree < len(values) else 0j


def coeffs(n):
    pot = [6., 3., 2.25, .5625]
    den = [1., 1.5, .5625]
    quotient = np.zeros(n+2,complex)
    for k in range(len(quotient)):
        quotient[k] = (prod_co(pot,k) - sum(den[j]*quotient[k-j]
                                             for j in range(1,min(k+1,len(den)))))
    Q = -quotient
    Q[0] += 16*DRIVE**2
    Q[1] += 8j*DRIVE+16*DRIVE**2
    return [0,0,1,-1], [-4j*DRIVE,2,(-3+8j*DRIVE)], Q


def series(part, k_hor, degree, ep_tag):
    ep = "full" if part=="unsplit" else part
    co = constants(ep, ep_tag)
    b = co["log_sigma"]
    src = {int(v["power"]):ccol(v) for v in read_table(f"bondi_parts_scri{ep_tag}.csv")
           if v["component"]==ep}
    # L(C_hor) starts at scri at power zero, leaving the finite part untouched.
    rho, nfft = .2, 64
    sigma = rho*np.exp(2j*np.pi*np.arange(nfft)/nfft)
    hct = np.fft.fft(horizon_counter_source(sigma,k_hor))/nfft
    A, B, V = coeffs(degree+2)
    def op(j,k):
        return (j*(j-1)*prod_co(A,k-j+2)+j*prod_co(B,k-j+1)+prod_co(V,k-j))
    def comm(j,k):
        # [sigma^k] (L[sigma^j log(sigma)]-log(sigma)*L[sigma^j])
        return (2*j-1)*prod_co(A,k-j+2)+prod_co(B,k-j+1)
    H = np.zeros(degree+2,complex)
    H[0] = 1
    u = np.zeros(degree+1,complex)
    for k in range(degree+1):
        H[k+1] = -sum(op(j,k)*H[j] for j in range(k+1))/(B[0]*(k+1))
        if k<degree:
            rhs = src[k]+hct[k]/rho**k+b*sum(comm(j,k)*H[j] for j in range(k+2))
            u[k+1] = (rhs-sum(op(j,k)*u[j] for j in range(k+1)))/(B[0]*(k+1))
    assert abs(src[-1]+b*B[0]) < 1e-10
    return H[:degree+1], u, b


def at_cut(inp, name, cut_panel, degree, high=.135):
    g = inp.g
    ep = "full" if name=="unsplit" else name
    c = constants(ep,inp.endpoint_tag)
    k = inp.k[name]
    H, U, b = series(name,k,degree,inp.endpoint_tag)
    start = g.maps[cut_panel][0]
    op = g.operator(DRIVE)[start:,start:].tolil()
    tt = g.t[start:]
    sigma = g.sigma[start:]
    s0 = sigma[0]
    h0 = P.polyval(s0,H)
    hr = P.polyval(s0,P.polyder(H))/h0
    u0 = P.polyval(s0,U)
    ur = P.polyval(s0,P.polyder(U))-hr*u0-b*h0/s0
    # Reconstruct the t-differentiation row of the first retained panel.
    indices = g.maps[cut_panel]
    X = -np.cos(np.pi*np.arange(g.order+1)/g.order)
    drow = (cheb.chebvander([-1.],g.order-1)
            @ cheb.chebder(np.eye(g.order+1),axis=0)
            @ np.linalg.inv(cheb.chebvander(X,g.order)))[0].astype(complex)
    drow *= 2/(g.bounds[cut_panel+1]-g.bounds[cut_panel])
    dsdt = g.a/(g.a+(1-g.a)*tt[0])**2
    drow[0] -= hr*dsdt
    op[0,:] = 0
    op[0,:(g.order+1)] = drow
    profile = np.empty(len(tt),complex)
    at_h = abs(1-sigma)<high
    profile[at_h] = P.polyval(1-sigma[at_h],inp.horizon[name])
    other = ~at_h
    profile[other] = ([ccol(inp.raw[t],name) for t in tt[other]]
                       +horizon_counter_source(sigma[other],k))
    # This field has only the power and horizon subtractions; its log remains raw.
    for j in range(4):
        v = c[f"c{j}"]*(2/sigma)**j
        profile += apply_pencil(sigma,v,-j*v/sigma,j*(j+1)*v/sigma**2)
    rhs = profile*g.bweight[start:]
    rhs[0] = ur*dsdt
    sol0 = spsolve(op.tocsc(),rhs)[0]
    finite = (sol0-u0)/h0+b*np.log(s0)
    return np.sqrt(6)*(finite+c["D"])


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid",choices=GRIDS,default="c63")
    o = parser.parse_args()
    inp = Inputs(o.grid)
    rows=[]
    for panel in [1,2]:
        for deg in [8,10,12]:
            for name in NAMES+["unsplit"]:
                z = at_cut(inp,name,panel,deg)
                row = dict(grid=o.grid,cut_t=BOUNDS[panel],series_degree=deg,component=name)
                put(row,"assigned_strain",z)
                rows.append(row)
    write(f"volume_finite_boundary_{o.grid}.csv",rows)
    for r in rows[16:24]:
        print(r["component"],ccol(r,"assigned_strain"))

if __name__ == "__main__":
    main()

