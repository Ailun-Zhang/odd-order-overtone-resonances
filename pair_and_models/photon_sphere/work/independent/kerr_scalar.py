"""Regular scalar Kerr resolvent in a Leaver hyperboloidal frame, M=1.

The radial operator maps a Chebyshev series to a Gegenbauer (lambda=2)
series. Series regularity closes the finite section at characteristic
endpoints. A separate Leaver recurrence supplies reference poles.
"""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import sys
import numpy as np
from scipy import fft, linalg, optimize, sparse, special
from scipy.sparse import linalg as spla


@lru_cache(maxsize=12)
def angular_basis(m, size):
    """Same-parity spherical harmonics of azimuth m, evaluated at phi=0."""
    ell = m + 2*np.arange(size)
    up = lambda j: np.sqrt((j*j-m*m)/(4.*j*j-1))
    main = up(ell)**2 + up(ell+1)**2
    high = up(ell[:-1]+1)*up(ell[:-1]+2)
    cos2 = np.diag(main) + np.diag(high, 1) + np.diag(high, -1)
    u, w = special.roots_legendre(max(48, 4*(m+2*size)+3))
    harmonics = special.sph_harm_y(ell[:, None], m, np.arccos(u)[None, :], 0.).real
    return ell*(ell+1.), cos2, harmonics, u, 2*np.pi*w


def angular(m, c, size=9):
    """Analytic angular c-normalization b.T b=1; positive leading real part."""
    diagonal, cos2, _, _, _ = angular_basis(m, size)
    if c == 0:
        v = np.zeros(size, complex)
        v[0] = 1
        return complex(diagonal[0]), v
    eigs, vec = linalg.eig(np.diag(diagonal)-c*c*cos2, check_finite=False)
    k = eigs.real.argmin()
    b = vec[:, k]
    b = b / np.sqrt(b @ b)
    if b[0].real < 0:
        b = -b
    return complex(eigs[k]), b


def horizon(a):
    eps = math.sqrt((1.-a)*(1.+a))
    return 1.+eps, 1.-eps, 2*eps


def _leaver(w, a, m, n, depth, angular_size):
    """Spin-zero specialization of the general confluent-Heun radial CF."""
    rp, rm, d = horizon(a)
    common = (2*(w-m/2)+m*(1-a))/d
    xi = -1j*(common+w)
    eta = -1j*(common-w)
    p = 0.5j*w*d
    aa = 1+xi+eta-2j*w
    gam, de = 1+2*eta, 1+2*xi
    mean = (gam+de)/2
    sep = angular(m, a*w, angular_size)[0]
    sig = sep+(a*a-8)*w*w+p*(2*aa+gam-de)+(1-mean)*mean
    b1 = 4*p-2*aa+gam-de
    b0 = aa*(4*p-de)-sig
    j = np.arange(depth+1, dtype=float)
    upper = (j+1)*(j+de)
    middle = j*(-2*j+b1)+b0
    lower = (j+aa-1)*(j+aa-gam)
    # The tail of the continued fraction is a tridiagonal Schur complement.
    # For c_n=1 and c_(depth+1)=c_depth, solve for c_(n+1) in compiled
    # LAPACK. This is pivoted elimination of precisely the same recurrence.
    right_rhs = np.zeros(depth-n, complex)
    right_rhs[0] = -lower[n+1]
    tail = 1-np.sqrt(-2j*w*d/depth)+(-.75-2j*w*rp)/depth
    middle[-1] += upper[-1]*tail
    _, _, _, result, info = linalg.lapack.zgtsv(lower[n+2:], middle[n+1:],
        upper[n+1:-1], right_rhs, overwrite_dl=True, overwrite_d=True,
        overwrite_du=True, overwrite_b=True)
    if info:
        raise ArithmeticError(f"tridiagonal CF evaluation failed, info={info}")
    right = result[0]
    left = 0j
    for k in range(n):
        left = -upper[k]/(middle[k]+lower[k]*left)
    return middle[n]+lower[n]*left+upper[n]*right


def cf_root(a, m, n, seed, depth=None, angular_size=9):
    eps = horizon(a)[2]/2
    if depth is None:
        depth = max(500, math.ceil(32/eps))
    def condition(w):
        return _leaver(w, a, m, n, depth, angular_size)
    # Absolute frequency tends to m/2 while the natural step is epsilon.
    h = eps*2.e-6
    w = complex(seed)
    for _ in range(18):
        val = condition(w)
        deriv = (condition(w+h)-condition(w-h))/(2*h)
        corr = val/deriv
        w -= corr
        if abs(corr) < 2e-15:
            return w
    if abs(corr) < min(5e-12, 2e-8*eps):
        return w
    raise ArithmeticError(f"Leaver inversion failed at a={a}, m={m}, n={n}, w={w}")


_SEEDS = {2: (.48364-.09676j, .46385-.29560j, .43054-.50856j),
          3: (.67537-.09650j, .66067-.29228j, .63363-.4960j)}
_STEP = .10


@lru_cache(maxsize=None)
def _continuation(k, m):
    if k == 0:
        return tuple(cf_root(0., m, n, w) for n, w in enumerate(_SEEDS[m]))
    a = -math.expm1(-2*k*_STEP)
    old = _continuation(k-1, m)
    return tuple(cf_root(a, m, n, m/2+(w-m/2)*math.exp(-_STEP))
                 for n, w in enumerate(old))


@lru_cache(maxsize=128)
def get_poles(a, m=2):
    """Use Schwarzschild continuation or near-extremal ZDM seeds for n=0,1,2."""
    if not (0 <= a < 1) or m not in _SEEDS:
        raise ValueError('0 <= a < 1 and l=m=2,3 supported')
    eps = horizon(a)[2]/2
    if eps < .00025:
        # Direct binary64 elimination loses small terms in very deep tails.
        # This project provides an equivalent shifted-ratio long-double CF.
        workdir = str(Path(__file__).resolve().parents[1])
        if workdir not in sys.path:
            sys.path.insert(0, workdir)
        from scans.deep_cf import get_poles as wide_poles
        return tuple(wide_poles(a,m))
    if eps < .012:
        # The co-rotating ZDM continuation is uniquely resolved in the
        # extremal near-zone frequency. Perturbations of these seeds are far
        # smaller than one adjacent-mode spacing; verify via independent roots.
        Aext = angular(m, m/2)[0].real
        delta = np.sqrt(7*m*m/4-.25-Aext)
        return tuple(cf_root(a, m, n, m/2-eps/2*(delta+1j*(n+.5)))
                     for n in range(3))
    t = -.5*math.log1p(-a)
    k = math.floor(t/_STEP)
    refs = _continuation(k, m)
    if abs(t-k*_STEP)<5e-15:
        return refs
    return tuple(cf_root(a, m, n, m/2+(w-m/2)*math.exp(k*_STEP-t))
                 for n, w in enumerate(refs))


def radial_coefficients(a, m, w, separation):
    """Polynomial multipliers of u_x and u (constant first)."""
    rp, _, d = horizon(a)
    sig = w + (2*(w-m/2)+m*(1-a))/d
    b0 = 1-2j*sig
    b1 = -2*b0 + 2*(1j*w*d+2j*w-1)
    b2 = b0-2*(2j*w-1)
    c0 = (1j*w*d+2j*w-1+4*w*d*sig-(4j*w-1)*2j*sig
          + 2*a*m*w-a*a*w*w-separation)
    c1 = -(4j*w-1)*b0
    return b0, b1, b2, c0, c1


@lru_cache(maxsize=32)
def _derivatives(N):
    # Padding retains routes through degree N+1 before projection.
    size = N+5
    j = np.arange(size, dtype=float)
    eye = sparse.eye(size, format="csc")
    def bands(diags, offsets):
        return sparse.diags(diags, offsets, shape=(size,size), format="csc")
    # S0 and S1 convert Chebyshev to C^(1) and then C^(2).
    s0 = bands([np.r_[1., np.full(size-1, .5)], -.5*np.ones(size-2)], [0,2])
    s1 = bands([1/(j+1), -1/(j[2:]+1)], [0,2])
    to2 = s1 @ s0
    first = s1 @ bands([2*j[1:]], [1])
    second = bands([8*j[2:]], [2])
    xmul = bands([.5*np.ones(size), (j[:-1]+1)/(4*(j[:-1]+2)),
                  (j[1:]+3)/(4*(j[1:]+2))], [0,-1,1])
    x2 = xmul @ xmul
    def crop(mat):
        return mat[:N+1,:N+1].tocsc()
    return tuple(map(crop, (xmul @ (eye-xmul) @ (eye-xmul) @ second,
                            first, xmul @ first, x2 @ first, to2, xmul @ to2)))


def nodal_to_coeff(values):
    coef = fft.dct(values, type=1) / (len(values)-1)
    coef[[0,-1]] *= .5
    return coef


def coeff_to_nodal(coef):
    a = np.array(coef, copy=True)*.5
    a[[0,-1]] *= 2
    return fft.dct(a, type=1)


class Solver:
    """Radial degree N; Lobatto grid x[0]=1 at scri, x[-1]=0 at horizon."""
    def __init__(self, a, N=96, m=2, angular_size=9, poles=None):
        self.a, self.m, self.N, self.angular_size = float(a), m, N, angular_size
        self.rp, self.rm, self.d = horizon(self.a)
        self.poles = np.asarray(get_poles(self.a, m) if poles is None else poles)
        self.omega_c = 2*self.poles[0]-self.poles[0].conjugate()
        self.x = (1+np.cos(np.pi*np.arange(N+1)/N))/2
        self.matrices = _derivatives(N)
        _, _, harmonics, mu, weights = angular_basis(m, angular_size)
        w0 = self.poles[0]
        A0, b0 = angular(m, self.a*w0, angular_size)
        self.u0_coeff = self.mode_coeff(w0, A0)
        self.u0 = coeff_to_nodal(self.u0_coeff)
        ang0 = b0 @ harmonics
        angular_cube = weights*ang0*abs(ang0)**2
        self.proj0 = harmonics @ angular_cube
        self.proj2 = harmonics @ (mu**2*angular_cube)
        self.shape = 3*self.u0*abs(self.u0)**2
        self.r_over_gap = (self.rp-self.rm*self.x)/self.d
        self.inv_gap = (1-self.x)/self.d
        # Multiplication in Chebyshev space preserves the physical small tail.
        # Sampling the cube then transforming back injects roundoff at large j.
        mul = np.polynomial.chebyshev.chebmul
        u = self.u0_coeff
        cube_coeff = 3*mul(mul(u, u), u.conjugate())
        rr = np.array([self.rp-.5*self.rm, -.5*self.rm])/self.d
        inv = np.array([.5, -.5])*self.a/self.d
        self.radial0_coeff = mul(mul(cube_coeff, rr), rr)
        self.radial2_coeff = mul(mul(cube_coeff, inv), inv)
        self.radial0_rhs = self.convert_rhs(self.radial0_coeff)
        self.radial2_rhs = self.convert_rhs(self.radial2_coeff)

    def operator(self, w, separation=None):
        if separation is None:
            separation = angular(self.m, self.a*w, self.angular_size)[0]
        b0,b1,b2,c0,c1 = radial_coefficients(self.a, self.m, w, separation)
        second, first, xfirst, x2first, conv, xconv = self.matrices
        return (second+b0*first+b1*xfirst+b2*x2first+c0*conv+c1*xconv).tocsc()

    def mode_coeff(self, w, separation=None):
        P = self.operator(w, separation)
        # Schur complement after setting the constant Chebyshev coefficient
        # to 1. Finally normalize u(1)=sum_j c_j to 1.
        high = spla.spsolve(P[1:,1:], -P[1:,0].toarray().ravel())
        coeff = np.r_[1., high]
        return coeff / np.sum(coeff)

    def mode_shape(self, w, separation=None):
        return coeff_to_nodal(self.mode_coeff(w, separation))

    def spectral_root(self, n, seed=None):
        """Independent root of the regular spectral finite section."""
        def condition(w):
            P = self.operator(w)
            high = spla.spsolve(P[1:,1:], -P[1:,0].toarray().ravel())
            return (P[0,:] @ np.r_[1., high])[0]
        if seed is None:
            seed = self.poles[n]+self.d*(1+1j)*3e-5
        return optimize.newton(condition, seed, x1=seed-self.d*(2+1j)*3e-5,
                               tol=9e-15, maxiter=25)

    def spectral_contour(self, n, radius_fraction=.018, nodes=16):
        """Locate the eigenvalue from two resolvent moments on an off-center circle.

        The projected probe is entry (0,0) of the regular spectral inverse,
        independent of the physical nonlinear source. The displacement of
        the circle center ensures that the method must find the eigenvalue.
        """
        pole = self.poles[n]
        spacing = min(abs(pole-v) for j,v in enumerate(self.poles) if j != n)
        radius = radius_fraction*spacing
        center = pole + (.21+.18j)*radius
        offsets = radius*np.exp(2j*np.pi*np.arange(nodes)/nodes)
        probe = np.zeros(self.N+1, complex)
        probe[0] = 1.
        vals = np.array([spla.spsolve(self.operator(center+d),probe)[0] for d in offsets])
        terms = offsets*vals
        strength = abs(np.mean(terms))/np.mean(abs(terms))
        if strength < .09:
            raise ArithmeticError("Spectral probe does not resolve an enclosed pole")
        return center+np.mean(offsets*terms)/np.mean(terms)

    def solve_rhs(self, w, values, separation=None):
        """Solve L(w)u=f at Lobatto nodes. Return the nodal radial profile."""
        f = self.convert_rhs(nodal_to_coeff(values))
        u = spla.spsolve(self.operator(w, separation), f)
        return coeff_to_nodal(u)

    def convert_rhs(self, coef):
        # Each conversion only couples j and j+2 in this direction.
        size = self.N+5
        c = np.zeros(size, complex)
        k = min(size, len(coef))
        c[:k] = coef[:k]
        c[1:] *= .5
        c[:-2] -= c[2:]
        one = c/(1+np.arange(size))
        return (one[:-2]-one[2:])[:self.N+1]

    def source(self, w):
        A, b = angular(self.m, self.a*w, self.angular_size)
        f = self.shape*((b @ self.proj0)*self.r_over_gap**2
                        + (b @ self.proj2)*(self.a*self.inv_gap)**2)
        return A, f

    def z(self, w):
        A, b = angular(self.m, self.a*w, self.angular_size)
        f = (b @ self.proj0)*self.radial0_rhs+(b @ self.proj2)*self.radial2_rhs
        return np.sum(spla.spsolve(self.operator(w, A), f))

