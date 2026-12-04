"""Analytic regular part obtained by setting one MST connection coefficient to zero.

The two-sided MST secular equation through O(epsilon**2) requires just the
central and two adjacent coefficients. Derivatives below implement implicit
differentiation of this algebraic secular equation. No QNMs are fitted.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from mpmath import mp
from leaver_mp import angular
from matched import cubic


def coefficients(m=2,s=-2,size=22):
    # The angular eigenvalue and derivatives follow from spectral perturbation
    # about real c=m/2. Eigenvectors are real orthonormal at this point.
    from leaver_mp import angular_bands
    spherical, cos0, cos1, sq0, sq1, sq2 = angular_bands(m,size,mp.dps)
    C, C2 = mp.matrix(size), mp.matrix(size)
    for k in range(size):
        C[k,k] = cos0[k]
        C2[k,k] = sq0[k]
        if k+1 < size:
            C[k,k+1] = C[k+1,k] = cos1[k]
            C2[k,k+1] = C2[k+1,k] = sq1[k]
        if k+2 < size:
            C2[k,k+2] = C2[k+2,k] = sq2[k]
    c0 = mp.mpf(m)/2
    mat = mp.diag(spherical) + 2*s*c0*C - c0*c0*C2
    values, vectors = mp.eigsy(mat)
    v = vectors[:,0]
    deriv = 2*s*C - 2*c0*C2
    d1 = (v.T*deriv*v)[0]
    d2 = -2*(v.T*C2*v)[0]
    for j in range(1,size):
        d2 += 2*((vectors[:,j].T*deriv*v)[0])**2/(values[0]-values[j])
    return values[0], d1, d2


def regular_series(angular_coeffs, n, m=2, s=-2):
    a0,a1,a2 = angular_coeffs
    delt = mp.sqrt(7*m*m/4-(s+mp.mpf('0.5'))**2-a0)
    v0 = -mp.mpf('0.5')-mp.j*delt
    def secular(v,e):
        chi = mp.sqrt(1-e*e)
        tau = -mp.j*(v+n+1)
        u = m*chi + e*tau
        c = chi*u/2
        dc = c-mp.mpf(m)/2
        lam = a0+a1*dc+a2*dc**2/2+c*c-2*m*c+s*(s+1)
        def al(L):
            return mp.j*u*e*((L+1+s)**2+u*u)*(L+1+mp.j*tau)/((L+1)*(2*L+3))
        def be(L):
            return L*(L+1)-lam+u*u+u*e*tau*(1+(s*s+u*u)/(L*(L+1)))
        def ga(L):
            return al(-L-1)
        return be(v)-al(v)*ga(v+1)/be(v+1)-ga(v)*al(v-1)/be(v-1)
    # Ordinary derivatives at (v0,0) of the finite, rational secular equation.
    at = (v0,mp.mpf(0))
    ev = mp.diff(secular,at,(1,0))
    v1 = -mp.diff(secular,at,(0,1))/ev
    v2 = -(mp.diff(secular,at,(0,2))/2 + mp.diff(secular,at,(1,1))*v1
           + mp.diff(secular,at,(2,0))*v1**2/2)/ev
    return [mp.mpf(m)/2,-mp.j*(v0+n+1)/2, -mp.mpf(m)/4-mp.j*v1/2,-mp.j*v2/2]


if __name__ == '__main__':
    mp.dps = 45
    for m in (2,3):
        coeff = coefficients(m=m)
        print('m',m,'A,A-prime,A-double-prime',[mp.nstr(x,18) for x in coeff])
        P = [regular_series(coeff,n,m) for n in range(3)]
        for n,w in enumerate(P):
            print(n, [mp.nstr(x,17) for x in w])
        print('pure-pole cubic detuning', [mp.nstr(cubic((P[0][j],P[1][j])),17) for j in range(4)])

