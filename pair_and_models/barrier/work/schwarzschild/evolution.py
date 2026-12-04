"""Retarded 1+1 evolutions at finite radii on the two sides of the scalar barrier."""
import numpy as np
from scipy import linalg
from barrier import GAUNT, coords, coupling, divided_odd, harmonics


def primitive(w, s):
    # Twice-integrated source for the first two partially illuminated time cells.
    w = np.maximum(w, 0)
    return (np.expm1(s*w)-s*w)/s**2


def evolve_physical(barrier, dx, tmax=35., observers=(-8., 8.), offset=0j):
    """Explicit centered wave scheme, 4th-order space and 2nd-order time.

    The nonlinear fields start at zero before the hyperboloidal initial surface.
    Integrate each switched exponential exactly against the leapfrog time tent.
    The two complex source harmonics give the full real evolution by conjugation.
    """
    dt = dx/2
    end = np.ceil((tmax+max(abs(q) for q in observers)+4)/dx)*dx
    count = round(end/dx)
    x = np.arange(-count,count+1)*dx
    z, rho, height = coords(x)
    p, hx = z*z*rho, 1-2*z*z
    v = p*(6+z)
    mode = barrier.modes[0]
    odd, der = harmonics(mode, z, p, hx)
    shape = np.array([odd[0]*coupling(x), odd[1]*coupling(x), *der])*GAUNT
    s = np.array([2*mode.s+mode.s.conjugate()+offset, 3*mode.s]*2)
    weights = (2*np.sinh(s*dt/2)/s)**2
    interior_src = shape * weights[:,None] * np.exp(-s[:,None]*height)
    steps = round(tmax/dt)
    indexes = [round(o/dx)+count for o in observers]
    history = np.empty((steps+1, len(observers),4), complex)
    now = np.zeros_like(shape)
    before = np.zeros_like(now)
    for step in range(steps+1):
        history[step] = now[:,indexes].T
        if step == steps:
            break
        t = step*dt
        w = t-height
        # Boundaries are outside the backward light cone and the field vanishes there.
        later = 2*now-before
        later[:,2:-2] += ((-now[:,4:]+16*now[:,3:-1]-30*now[:,2:-2]
                          +16*now[:,1:-3]-now[:,:-4])*(dt/dx)**2/12
                          -dt**2*v[2:-2]*now[:,2:-2])
        lit = w >= dt
        later[:,lit] += interior_src[:,lit] * np.exp(s[:,None]*t)
        edge = (w > -dt) & ~lit
        if edge.any():
            we = w[edge][None,:]
            sw = s[:,None]
            area = primitive(we+dt,sw)-2*primitive(we,sw)+primitive(we-dt,sw)
            later[:,edge] += shape[:,edge]*area
        before,now = now,later
    return np.arange(steps+1)*dt, history


def evolve_scri(barrier, times, offset=0j, return_state=False):
    """Propagate both complex harmonics of the localized b coupling to both ends."""
    from scipy.integrate import solve_ivp
    z = barrier.z
    base = barrier.modes[0]
    s = np.array([2*base.s+base.s.conjugate()+offset, 3*base.s])
    odd, _ = harmonics(base, z, barrier.p, barrier.hx)
    source = np.stack(odd, axis=1)*GAUNT*divided_odd(z)[:,None]/barrier.mass[:,None]
    n = len(z)
    def rhs(t, flat):
        state = flat.reshape(2*n,2)
        u, v = state[:n], state[n:]
        acc = -(barrier.k@u+barrier.c@v)/barrier.mass[:,None]
        acc += source*np.exp(s*t)
        return np.vstack((v,acc)).ravel()
    sol = solve_ivp(rhs, [0., times[-1]], np.zeros(4*n,complex), method='DOP853',
                    t_eval=times, rtol=8e-11, atol=1e-14)
    if not sol.success:
        raise RuntimeError(sol.message)
    state = sol.y.reshape(2*n,2,-1)
    return state if return_state else state[:n]


def frequency_response(barrier, channel, s, raw):
    """Outgoing forced particular at complex s; regularize both ends for raw derivative."""
    z = barrier.z
    if channel == 'odd':
        return linalg.solve(barrier.pencil(s), raw*GAUNT*divided_odd(z)), np.zeros_like(z)
    # The Laurent/log pieces allow a smooth regular remainder on the Lobatto grid.
    # f(z)/P is the divided source, with P=z^2(1-z).
    f = GAUNT*raw
    leading = f[-1]/(2*s)
    m0 = 4*s*s+6
    log_i = (leading*m0-f[-1]-(barrier.d@f)[-1])/(2*s)
    log_h = -f[0]/(2*s)
    from numpy.polynomial import Polynomial as Poly
    p = Poly([0,0,1,-1])
    adv = p.deriv()+2*s*Poly([1,0,-2])
    mass = Poly([m0,4*s*s+4*s+1])
    def op(poly):
        return -p*poly.deriv(2)-adv*poly.deriv()+mass*poly
    def local_series(horizon, amp, order=5):
        coord = Poly([1,-1]) if horizon else Poly([0,1])
        poly = Poly([amp])
        for n in range(order):
            err = op(poly)(coord).coef[n] if horizon else op(poly).coef[n]
            test = op(coord**(n+1))
            if horizon:
                test = test(coord)
            poly += coord**(n+1)*(-err/test.coef[n])
        return poly
    vi, vh = local_series(False,log_i), local_series(True,log_h)
    mid = z[1:-1]
    gap = 1-mid
    pp, aa = p(mid), adv(mid)
    LG = (leading*(2*s/mid**2+m0/mid+4*s*s)
          + op(vi)(mid)*np.log(mid) + pp*vi(mid)/mid**2
          -(2*pp*vi.deriv()(mid)+aa*vi(mid))/mid
          + op(vh)(mid)*np.log1p(-mid)+pp*vh(mid)/gap**2
          +(2*pp*vh.deriv()(mid)+aa*vh(mid))/gap)
    residual = np.zeros_like(f)
    residual[1:-1] = f[1:-1]/pp-LG
    # Extrapolate the finite residual to avoid subtracting infinite endpoint pieces.
    for endpoint, sl in [(0, slice(1,7)), (-1, slice(-7,-1))]:
        zz = z[sl]-z[endpoint]
        residual[endpoint] = Poly.fit(zz, residual[sl], 4)(0.)
    regular = linalg.solve(barrier.pencil(s), residual)
    def total_at(zz):
        from barrier import to_cheb
        from numpy.polynomial.chebyshev import chebval
        return (chebval(2*zz-1,to_cheb(regular)) + leading/zz
                + vi(zz)*np.log(zz)+vh(zz)*np.log1p(-zz))
    return total_at, (leading, log_i, log_h)
