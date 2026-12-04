'Prescribed conformal mass tail on scalar Kerr. Two-region and full-pencil residues.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy import integrate, special

HERE = Path(__file__).resolve().parent
PROJECTION_DIR = (_RELEASE_ROOT / 'near_horizon/projection') / "work"
sys.path.insert(0, str(PROJECTION_DIR))
from radial import MatchedScalar, Rung, horizon_coeff
from scalar_match import linear_data
from kerr_scalar import angular


def inner_primitive(hs, s, cuts):
    """Horizon finite part and regular near-region evolution at leading order."""
    m, order, start = 2, 32, 0.06
    coeff = [Rung(0, n).ode_coeff(0, h)[1] for n, h in enumerate(hs)]
    series = [horizon_coeff(c, order) for c in coeff]
    js = np.arange(order)
    # U^-h1 (1+y)^(-2im) times (-2(1+2y)+6s-8s^2/(1+y)).
    z_series = np.r_[1, np.cumprod((hs[1]-2j*m-js)/(js+1))]
    potential = -8*s*s*(-1.)**np.arange(order+1)
    potential[0] += -2+6*s
    potential[1] -= 4
    arr = potential
    for polynomial in [*series, z_series]:
        arr = np.convolve(arr, polynomial)[:order+1]
    powers = np.arange(order+1)+1-hs[1]
    first = arr @ (start**powers/powers)
    val = np.polynomial.polynomial.polyval
    dpoly = np.polynomial.polynomial.polyder
    data = [q for f in series for q in (val(start, f), val(start, dpoly(f)))]

    def rhs(t, state):
        y = np.exp(t)
        z = 1+y
        result = []
        for j, (b0, b1, _, c0, _) in enumerate(coeff):
            f, df = state[2*j:2*j+2]
            result += [y*df, -((b0+b1*y)*df+c0*f)/z]
        q = -2*(1+2*y)+6*s-8*s*s/z
        result.append(y*(y/z)**(-hs[1])*z**(-2j*m)*state[0]*state[2]*q)
        return result

    solution = integrate.solve_ivp(rhs, (np.log(start), np.log(max(cuts))),
        [*data, first], t_eval=np.log(cuts), method="DOP853", rtol=5e-13, atol=2e-15)
    assert solution.success
    return solution.y[-1]


class Exterior:
    """Two evaluations of the synchronous outgoing Whittaker integral.

    Integrate from the wave zone on two different contours. The direct form
    uses (Delta h')' B^2. The second uses -2 Delta h' B B' and the lower face.
    The integration tracks z B' to condition the ODE near the singular point.
    """
    def __init__(self, match, zmin, by_parts=False):
        mp.mp.dps = 42
        m = match.m
        lam = m*m-match.delta**2-.25
        norm = mp.exp(mp.j*m/2)*(-mp.j*m)**(-mp.j*m)
        def wave(z):
            return norm*mp.whitw(mp.j*m, match.h-.5, -mp.j*m*z)/z

        def density(z, f, df):
            if by_parts:
                return 2*z*z/(1+z)**2*f*df
            return -2*z/(1+z)**3*f*f

        far = 36+4j if by_parts else 32.
        def tail(n):
            nodes, weights = special.roots_laguerre(n)
            terms = []
            for x, w in zip(nodes, weights):
                z = far+mp.j*float(x)/m
                f = wave(z)
                df = mp.diff(wave, z) if by_parts else 0
                terms.append(float(w)*mp.exp(float(x))*mp.j/m*density(z, f, df))
            return complex(sum(terms))
        t0, t1 = tail(14), tail(22)
        assert abs(t1-t0)<2e-13
        f0, df0 = complex(wave(far)), complex(mp.diff(wave, far))
        initial = [f0, far*df0, t1]

        def derivative(z, state):
            f, zdf, _ = state
            v = m*m*(1+z/2)**2-lam
            return np.array([zdf/z, -(zdf+v*f)/z, -density(z, f, zdf/z)])
        opt = dict(method="DOP853", rtol=3e-13, atol=3e-16)
        if by_parts:
            join = 1.
            leg = integrate.solve_ivp(lambda t, u:(join-far)*derivative(far+t*(join-far),u),
                                      (0,1), initial, **opt)
            assert leg.success
            initial = leg.y[:,-1]
            far = join
        far = float(far)
        self.sol = integrate.solve_ivp(lambda l,u:np.exp(l)*derivative(np.exp(l),u),
                (np.log(far),np.log(zmin)), initial, dense_output=True, **opt)
        assert self.sol.success
        self.by_parts = by_parts

    def at(self, z):
        f, _, val = self.sol.sol(np.log(z))
        if self.by_parts:
            val += z*z/(1+z)**2*f*f
        return val


def full_residue(dom, hs, ws):
    """Solve inhomogeneous exact Kerr pencil and enforce the value jump."""
    nu1 = -1j*hs[1]
    a, e, t = dom.spin, dom.eps, dom.nodes
    f0 = dom.homogeneous(-1j*hs[0])
    sigma = -2*ws[0].imag
    b = 2*dom.rp
    # 1/r and (r+rp)/(r-rm) remain finite at scri, including t=0.
    ir = t/(dom.gap+dom.rm*t)
    ratio = 1+2*t/dom.gap
    c0 = -2*(1-a*a*ir)*ir**2+2*sigma*(2*b-a*a)*ir**2
    c0 += sigma*sigma*ir*(-4*b*ratio+a*a)
    c2 = -sigma*sigma*ir*a*a
    v0, v1 = [angular(2,a*w)[1] for w in ws]
    ang0, ang2 = v1@v0, v1@dom.sph[1]@v0
    source = f0*(c0*ang0+c2*ang2)
    mat, weights = dom.pencil(nu1)
    numerator = -dom.jump(mat.solve(weights*source))
    def slope(h):
        return (dom.jump(dom.homogeneous(nu1+h))-dom.jump(dom.homogeneous(nu1-h)))/(2*h)
    derivative = (4*slope(1e-4)-slope(2e-4))/3
    return dom.kappa*numerator/derivative


def main():
    match = MatchedScalar(2)
    outer = Exterior(match, 2e-8)
    ibp = Exterior(match, 2e-8, True)
    with (HERE/"scalar_completion.csv").open("w",newline="") as stream:
        out = csv.writer(stream)
        out.writerow("eps degree xcut zcut near outer predicted direct abs_error rel_error outer_ibp_diff R_unit_charge inverse_norm".split())
        for e in (4e-4,1e-4,2.5e-5,6.25e-6,1.5625e-6,3.90625e-7):
            for degree in (18,26):
                dom,hs,ws,amp,wp,_ = linear_data(e, degree, match)
                direct_R = full_residue(dom,hs,ws)
                sigma = -2*ws[0].imag
                Q = abs(ws[0])**2/(16*np.pi*sigma)
                scale = -1j*e*Q/dom.kappa
                cuts = np.array([.65,1.3])*e**(-.5)
                inside = inner_primitive(hs,sigma/e,cuts)*e
                phase = np.exp(1j*(ws[1]-ws[0])*(dom.rp+2*np.log(dom.gap)))
                for y, integral in zip(cuts, inside):
                    z = e*(1+2*y)
                    near = scale*dom.gap*amp[0]*phase*integral/wp
                    ext = scale*outer.at(z)/(amp[1]*wp)
                    total = near+ext
                    direct = scale*direct_R
                    row = (e, degree,1+2*y,z,near,ext,total,direct,abs(total-direct),
                           abs(total/direct-1),abs(outer.at(z)-ibp.at(z)),direct_R,1/(amp[1]*wp))
                    out.writerow(row)
                print(e, degree, "eps K",direct,"matched",total,"rel",row[9],flush=True)
                stream.flush()
    with (HERE/"scalar_exterior.csv").open("w",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["r_minus_1","direct_integral","by_parts","absolute_difference"])
        for z in (0.04,0.004,0.0004,0.00004,2e-8):
            v,u = outer.at(z),ibp.at(z)
            w.writerow([z,v,u,abs(v-u)])
            print("Whittaker",z,v,abs(v-u))


if __name__ == "__main__":
    main()
