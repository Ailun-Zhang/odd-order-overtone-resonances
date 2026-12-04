"""Time marching on real hyperboloidal slices of the Schwarzschild exterior.

M=1, x=2/r on [0,1] (scri then horizon), tau=t-h,
h=r+2 log(r/2)-2 log(1-2/r).  grid.evolve takes the *divided*
right-hand side R=4 S_*/p on the hyperboloidal slice, where
(d_*^2-d_t^2-V) Psi=S_* and p=x^2(1-x).
"""
from functools import lru_cache

import numpy as np
from numpy.polynomial import polynomial as poly
from scipy import integrate, linalg
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits


W220 = 0.37367168441804184 - 0.08896231568893569j


@lru_cache(maxsize=2)
def parent_coefficients(depth=1400):
    """Leaver's axial minimal solution, transformed to the unit-scri polar master.

    The recurrence and Chandrasekhar map follow radial/solve_quadratic.py.
    This linear seed uses the known eigenfrequency, and no forced radial field.
    Coefficients are in powers of y=1-x.
    """
    j = np.arange(depth+1, dtype=float)
    rho = -2j * W220
    up = (j+1)*(j+2*rho+1)
    diag = -(2*j**2+(8*rho+2)*j+8*rho**2+4*rho+3)
    low = (j+2*rho)**2-4
    ratio = np.empty(depth+1, complex)
    ratio[-1] = 1-np.sqrt(-4j*W220/depth)+(-0.75-4j*W220)/depth
    for k in range(depth, 0, -1):
        ratio[k-1] = -low[k]/(diag[k]+up[k]*ratio[k])
    axial = np.r_[1., np.cumprod(ratio[:-1])]
    axial /= axial.sum()
    beta = np.array([-1., 4., -2.])
    gamma = np.array([0., .5, -1., .5])
    extra = lfilter([0.,3.,-6.,3.], [7.,-3.], axial)
    zero = np.convolve(np.array([4.,0.,0.])+2j*W220*beta, axial)[:depth+1]
    first = 2*np.convolve(gamma, poly.polyder(axial))[:depth+1]
    polar = (extra+zero+first)/(4+2j*W220)
    return polar/polar.sum()


def cheb_grid(order):
    """Lobatto points and their first derivative matrix in x=2/r."""
    k = np.arange(order+1)
    theta = np.pi*k/order
    # Trigonometric differences retain accuracy at closely spaced endpoints.
    sigma = .5*(1-np.cos(theta))
    diff = np.sin(.5*(theta[:,None]+theta[None,:]))*np.sin(.5*(theta[:,None]-theta[None,:]))
    np.fill_diagonal(diff, 1.)
    c = (-1.)**k
    c[[0,-1]] *= 2.
    d = (c[:,None]/c[None,:])/diff
    np.fill_diagonal(d, 0.)
    np.fill_diagonal(d, -d.sum(axis=1))
    return sigma, d


class RWZGrid:
    """Polar Zerilli or axial Regge-Wheeler generator in physical M units.

    Both characteristic endpoints are evolved by the regular limiting PDE.
    The shape R of a projected drive exp(s tau) is the RHS of
    p U'' + (p'+4 b s) U' - (Vbar+8 x s+16(1+x)s^2) U = R.
    """
    def __init__(self, order, ell=2, parity="even"):
        if int(order) != order or order < 4 or int(ell) != ell or ell < 2:
            raise ValueError("Use integer order>=4 and ell>=2 for a radiative field")
        self.order, self.ell, self.parity = int(order), int(ell), parity
        x, d = cheb_grid(self.order)
        self.sigma, self.d = x, d
        self.p = p = x*x*(1-x)
        self.b = b = 1-2*x*x
        self.mass = m = 16*(1+x)
        self.pp = pp = x*(2-3*x)
        if parity in ("even", "polar"):
            lam = (ell-1)*(ell+2)/2
            v = (2*lam**2*(lam+1)+3*lam**2*x+4.5*lam*x**2+2.25*x**3)/(lam+1.5*x)**2
        elif parity in ("odd", "axial"):
            v = ell*(ell+1)-3*x
        else:
            raise ValueError("Use 'even' or 'odd' parity")
        self.vbar = v
        self.space = p[:,None]*(d@d)+pp[:,None]*d-np.diag(v)
        self.advection = 4*b[:,None]*d-np.diag(8*x)
        n = len(x)
        self.generator = np.block([[np.zeros((n,n)), np.eye(n)],
                                   [self.space/m[:,None], self.advection/m[:,None]]])

    def parent(self):
        """Unit-outgoing-master polar 220 eigenfunction on this grid at tau=0."""
        return poly.polyval(1-self.sigma, parent_coefficients())

    def evolve(self, times, initial=None, drive=None, full=False, method="expm",
               rtol=2e-11, atol=1e-14, velocity=False, max_step=np.inf):
        """Return the field at scri, or at every grid node if full=True.

        initial=(field, d_tau field) is specified at tau=0; default is zero.
        drive=None, (R, s) with nodal R and s=-i*Omega, or a function of t
        returning nodal divided source values. A modal drive evolves as another
        ODE alongside the field. 'expm' advances the initial value problem by
        repeated matrix exponential time steps. 'dop853' uses explicit RK;
        generic functions always use RK. velocity=True returns (field,velocity).
        """
        times = np.asarray(times, float)
        if (times.ndim != 1 or len(times) == 0 or times[0] < 0
                or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0)):
            raise ValueError("Expected finite increasing times >=0")
        n = len(self.sigma)
        if initial is None:
            q0 = np.zeros(2*n, complex)
        else:
            q0 = np.concatenate([np.broadcast_to(u, (n,)) for u in initial]).astype(complex)
            if q0.shape != (2*n,):
                raise ValueError("Initial data are (u, d_tau u)")
        generic = callable(drive)
        if drive is not None and not generic:
            shape, s = drive
            shape = np.broadcast_to(shape, (n,)).astype(complex)
        with threadpool_limits(limits=1, user_api="blas"):
            if generic or method == "dop853":
                g = self.generator.astype(complex)
                def rhs(t, q):
                    answer = g@q
                    if generic:
                        answer[n:] -= drive(t)/self.mass
                    elif drive is not None:
                        answer[n:] -= shape*np.exp(s*t)/self.mass
                    return answer
                if times[-1] == 0:
                    history = q0[None,:]
                else:
                    # Smooth modal data can conceal stiff endpoint-grid modes
                    # from the embedded error estimate until interpolation
                    # magnifies them. Bound the RK stage size for Lobatto points.
                    max_step = min(max_step, .4, 320./self.order**2)
                    sol = integrate.solve_ivp(rhs, (0.,times[-1]), q0, method="DOP853",
                                              t_eval=times, rtol=rtol, atol=atol,
                                              max_step=max_step)
                    if not sol.success:
                        raise ArithmeticError(sol.message)
                    history = sol.y.T
            elif method == "expm":
                g = self.generator.astype(complex)
                if drive is not None:
                    g = np.pad(g, ((0,1),(0,1)))
                    g[n:2*n, -1] = -shape/self.mass
                    g[-1, -1] = s
                    q0 = np.r_[q0, 1.]
                q = q0
                history = np.empty((len(times),2*n), complex)
                prev, dt, step = 0., -1., None
                for i,t in enumerate(times):
                    delta = t-prev
                    if delta:
                        if abs(delta-dt) > 100*np.finfo(float).eps*max(1.,t):
                            dt = delta
                            step = linalg.expm(dt*g)
                        q = step@q
                    history[i] = q[:2*n]
                    prev = t
            else:
                raise ValueError("Unknown integrator")
        u = history[:,:n] if full else history[:,0]
        v = history[:,n:2*n] if full else history[:,n]
        return (u,v) if velocity else u
