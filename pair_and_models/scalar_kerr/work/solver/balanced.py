"""Second compactification with geometric-mean radial scale for the Kerr throat.

Use the same physical hyperboloidal coordinates and frozen source as kerr_scalar.
An optional intermediate radial weight keeps the natural field O(1) across the
throat. All variants agree on the waveform coefficient at null infinity.
"""
from __future__ import annotations
from functools import lru_cache

import numpy as np
from scipy import sparse
from kerr_scalar import (Solver, angular, angular_basis, coeff_to_nodal,
                         get_poles, horizon, radial_coefficients)


@lru_cache(maxsize=12)
def mapped_matrices(N, kappa, halfscale, natural=False):
    # If x=y/f, f=kappa+(1-kappa)y, apply f^2*L_x to a trial Chebyshev
    # expansion in 2y-1. The result involves only polynomial multipliers.
    size = N+9
    j = np.arange(size, dtype=float)
    eye = sparse.eye(size, format="csc")
    def bands(diags, offsets):
        return sparse.diags(diags, offsets, shape=(size,size), format="csc")
    s0 = bands([np.r_[1.,np.full(size-1,.5)], -.5*np.ones(size-2)], [0,2])
    s1 = bands([1/(j+1), -1/(j[2:]+1)], [0,2])
    conv = s1 @ s0
    first = s1 @ bands([2*j[1:]], [1])
    second = bands([8*j[2:]], [2])
    yy = bands([.5*np.ones(size), (j[:-1]+1)/(4*(j[:-1]+2)),
                 (j[1:]+3)/(4*(j[1:]+2))], [0,-1,1])
    pp = eye-yy
    ff = kappa*eye+(1-kappa)*yy
    f2 = ff @ ff
    yp = yy @ pp
    # Factor polynomial multiplications for accuracy prior to finite section.
    static = (f2 @ ff @ yp @ pp @ second
              + 2*f2 @ yp @ ((1-kappa)*pp-eye) @ first)
    b0 = kappa*f2 @ pp @ pp @ first
    bw = 2j*f2 @ yy @ (halfscale*ff+2*pp) @ first
    cc0 = f2 @ conv
    cc1 = ff @ yy @ conv
    if natural:
        # L_x(f*v); the new radiation field is weighted with r-r+ + H.
        # Both endpoints still give the same physical null-infinity waveform.
        fprime = 1-kappa
        bb = 2*yp @ (fprime*pp-eye)
        aa = ff @ yp @ pp
        slope = ff @ first+fprime*conv
        static = aa @ ff @ second+2*fprime*aa @ first+bb @ slope
        b0 = kappa*pp @ pp @ slope
        bw = 2j*yy @ (halfscale*ff+2*pp) @ slope
        cc0 = ff @ conv
        cc1 = yy @ conv
    return tuple(z[:N+1,:N+1].tocsc() for z in (static,b0,bw,cc0,cc1))


class BalancedSolver(Solver):
    """Mapped grid y=(r-r+)/(r-r++H), with H=scale_factor*sqrt(d).

    In the natural rescaling u0 is v=u_old/f on these nodes. The generalized
    RHS returned by source() includes the row multiplier for the selected
    pencil; solve_rhs() takes such a RHS and returns its native radial field.
    The cube is multiplied in coefficient space when obtaining z.
    """
    def __init__(self, a, N=200, m=2, angular_size=9, poles=None, scale_factor=1., natural=False):
        self.a, self.m, self.N, self.angular_size = float(a), m, N, angular_size
        self.rp, self.rm, self.d = horizon(self.a)
        self.H = scale_factor*np.sqrt(self.d)
        self.kappa = self.d/self.H
        self.y = (1+np.cos(np.pi*np.arange(N+1)/N))/2
        self.f = self.kappa+(1-self.kappa)*self.y
        self.x = self.y/self.f
        self.poles = np.asarray(get_poles(self.a, m) if poles is None else poles)
        self.omega_c = 2*self.poles[0]-self.poles[0].conjugate()
        self.natural = natural
        self.mapped = mapped_matrices(N, self.kappa, self.H, natural)
        _, _, harmonics, mu, weights = angular_basis(m, angular_size)
        A0, b = angular(m,self.a*self.poles[0],angular_size)
        self.u0_coeff = self.mode_coeff(self.poles[0], A0)
        self.u0 = coeff_to_nodal(self.u0_coeff)
        ang = b @ harmonics
        cube = weights*ang*abs(ang)**2
        self.proj0 = harmonics @ cube
        self.proj2 = harmonics @ (mu**2*cube)
        mul = np.polynomial.chebyshev.chebmul
        radial_cube = 3*mul(mul(self.u0_coeff,self.u0_coeff), self.u0_coeff.conj())
        if natural:
            # The input/response u in the original x gauge equals f*v.
            # Hence the frozen original cubic divided by F_old is f times
            # the following squared-multiplier source formed from v.
            fcoef = np.array([.5*(1+self.kappa),.5*(1-self.kappa)])
            radial_cube = mul(radial_cube,fcoef)
        # f*r/(r-r-) and f*a/(r-r-) as polynomials in 2y-1.
        rh = self.rp/self.H
        rr = np.array([.5*(1+rh), .5*(1-rh)])
        inv = np.array([.5,-.5])*self.a/self.H
        self.radial0_coeff = mul(mul(radial_cube,rr),rr)
        self.radial2_coeff = mul(mul(radial_cube,inv),inv)
        self.radial0_rhs = self.convert_rhs(self.radial0_coeff)
        self.radial2_rhs = self.convert_rhs(self.radial2_coeff)
        self.shape = 3*self.u0*abs(self.u0)**2*(self.f if natural else 1.)
        self.r_over_gap = self.y+(1-self.y)*rh
        self.inv_gap = (1-self.y)/self.H

    def operator(self, w, separation=None):
        if separation is None:
            separation = angular(self.m,self.a*w,self.angular_size)[0]
        b0,_,_,c0,c1 = radial_coefficients(self.a,self.m,w,separation)
        fixed, d0, dw, q0, q1 = self.mapped
        return (fixed+b0*d0+w*dw+c0*q0+c1*q1).tocsc()

