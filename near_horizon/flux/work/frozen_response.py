"""Pole projection for a prescribed evolving-coefficient Teukolsky equation.

Ripley arXiv:2202.03837 Eq. (11), with M(t), a(t) substituted in its
coefficients at fixed hyperboloidal time, physical rho=1/r and fixed field.
This is a model. It omits the sourced Einstein completion. M_final = 1.
Run after spectrum.py and fluxes.py, from any directory.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
import sys
from pathlib import Path

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
LADDER_DIR = (_RELEASE_ROOT / 'spectrum/ladder') / "work" / "zdm"
sys.path.insert(0, str(LADDER_DIR))
from ringdown import angular_basis


def angular(w, a):
    spherical, cosine, cosine2 = angular_basis(2, 16)
    c = a * w
    values, vectors = linalg.eig(spherical - 4*c*cosine - c*c*cosine2)
    index = np.argmin(values.real)
    mode = vectors[:, index]
    mode *= np.exp(-1j * np.angle(mode[0]))  # unit ordinary norm, fixed phase
    angular_derivative = -4*cosine - 2*c*cosine2
    return values[index], mode, angular_derivative


def coefficients(rho, w, mass, a):
    """Spin -2, m=2 coefficients for R'', R', R, before angular separation."""
    s, m = -2, 2
    q2 = -rho**2*(1 - 2*mass*rho + a*a*rho**2)
    q1 = (2j*w - 2*(1+s)*rho
          + 2*(1j*w*(a*a-8*mass**2) + 1j*m*a + (s+3)*mass)*rho**2
          + 4*(2j*w*mass-1)*a**2*rho**3)
    q0 = ((a*a-16*mass**2)*w*w + 2*(m*a + 2j*s*mass)*w
          + 2*(4*(a*a-4*mass*mass)*mass*w*w
               + (4*m*a*mass - 4j*(s+2)*mass*mass + 1j*a*a)*w
               + 1j*m*a+(s+1)*mass)*rho
          + 2*(8*mass**2*w*w + 6j*mass*w - 1)*a*a*rho**2)
    return np.asarray([q2, q1, q0], dtype=complex)


class Grid:
    def __init__(self, e, degree):
        horizon = 1/(1+e)
        # Geometric subdomains resolve the radial scale r_+-r_- while
        # retaining a smooth exterior and both characteristic endpoints.
        cuts = [0., horizon]
        gap = 2*e/(1+e)**2
        while gap < 0.70*horizon:
            cuts.append(horizon-gap)
            gap *= 2.5
        cuts.sort()
        nodes = -.5*np.cos(np.pi*np.arange(degree+1)/degree) + .5
        weights = (-1.)**np.arange(degree+1)
        weights[[0, -1]] *= .5
        distances = nodes[:, None]-nodes[None, :]
        np.fill_diagonal(distances, 1)
        first = (weights[None, :]/weights[:, None])/distances
        np.fill_diagonal(first, 0.)
        np.fill_diagonal(first, -first.sum(axis=1))
        loc_r, loc_d, loc_d2 = [], [], []
        for left, right in zip(cuts, cuts[1:]):
            width = right-left
            loc_r.append(left+width*nodes)
            loc_d.append(first/width)
            loc_d2.append((first @ first)/width**2)
        self.rho = np.concatenate(loc_r)
        self.D = sparse.block_diag(loc_d, format="csr")
        self.D2 = sparse.block_diag(loc_d2, format="csr")
        self.size = self.rho.size
        self.junctions = list(range(degree, self.size-1, degree+1))
        self.active = np.ones(self.size)
        for i in self.junctions:
            self.active[i:i+2] = 0.
        self.column = (1-horizon**-1*self.rho + 2*e)**-2.5
        self.column /= self.column[0]
        self.e = e

    def operator(self, w, separation):
        a = np.sqrt((1-self.e)*(1+self.e))
        q2, q1, q0 = coefficients(self.rho, w, 1., a)
        q2 = -self.rho**2*(1-(1+self.e)*self.rho)*(1-(1-self.e)*self.rho)
        q2[-1] = 0.
        op = (sparse.diags(q2) @ self.D2 + sparse.diags(q1) @ self.D
              + sparse.diags(q0 + separation)).tolil()
        for i in self.junctions:
            op[i, :] = 0
            op[i, i:i+2] = [1., -1.]
            op[i+1, :] = self.D[i, :] - self.D[i+1, :]
        return op.tocsc()

    def border(self, w, separation):
        op = self.operator(w, separation) @ sparse.diags(self.column)
        scale = 1./np.asarray(abs(op).max(axis=1).toarray()).ravel()
        op = sparse.diags(scale) @ op
        # A unit forcing at the horizon; last row fixes scri amplitude.
        pin = sparse.csc_matrix(([1.], ([self.size-1], [0])), shape=(self.size, 1))
        norm = sparse.csc_matrix(([1.], ([0], [0])), shape=(1, self.size))
        bordered = splu(sparse.bmat([[op, pin], [norm, None]], format="csc"))
        source = np.zeros(self.size+1, complex)
        source[-1] = 1.
        mode = bordered.solve(source)[:-1]*self.column
        left = bordered.solve(source, trans="T")[:-1]*scale*self.active
        return mode, left

    def radial_action(self, q, mode):
        return q[0]*(self.D2 @ mode) + q[1]*(self.D @ mode) + q[2]*mode

    def forced(self, w, separation, source):
        op = self.operator(w, separation) @ sparse.diags(self.column)
        scale = 1./np.asarray(abs(op).max(axis=1).toarray()).ravel()
        solution = splu((sparse.diags(scale) @ op).tocsc()).solve(
            scale*self.active*source)
        return solution[0]  # column[0]=1 at scri


def response(e, w0, w1, degree, test_resolvent=False):
    a = np.sqrt((1-e)*(1+e))
    grid = Grid(e, degree)
    a0, s0, h0 = angular(w0, a)
    a1, s1, h1 = angular(w1, a)
    r0, left0 = grid.border(w0, a0)
    r1, left1 = grid.border(w1, a1)
    step = 1/32

    def norm(w, r, svec, h, left):
        dr = (coefficients(grid.rho, w+step, 1., a)
              - coefficients(grid.rho, w-step, 1., a))/(2*step)
        return left @ (grid.radial_action(dr, r) + a*(svec @ h @ svec)/(svec @ svec)*r)

    n0, n1 = norm(w0, r0, s0, h0, left0), norm(w1, r1, s1, h1, left1)
    result, residue_errors = [], []
    for dm, da in ((1., a), (0., -e/a)):
        # The radial coefficients are polynomials of degree at most four
        # on a straight (M,a) variation. Richardson is exact in arithmetic.
        def difference(h):
            return (coefficients(grid.rho, w0, 1+h*dm, a+h*da)
                    - coefficients(grid.rho, w0, 1-h*dm, a-h*da))/(2*h)

        radial = grid.radial_action((4*difference(step/2)-difference(step))/3, r0)

        def source(target):
            return ((target @ s0)*radial + da*w0*(target @ h0 @ s0)*r0)/(target @ target)

        diagonal = -(left0 @ source(s0))/n0
        # i* is the conversion from projected PDE source to time slope.
        # The ratio accounts for strain -> curvature -> strain at a pole.
        off_diagonal = 1j*(w0/w1)**2*(left1 @ source(s1))/n1
        result.extend([diagonal, off_diagonal])
        if test_resolvent:
            def residue_at_offset(h):
                values = []
                for shift in (-h, h):
                    w = w1+shift
                    separation, target, _ = angular(w, a)
                    values.append(grid.forced(w, separation, source(target)))
                return .5*h*(values[1]-values[0])

            offset = .01*e/(2*(1+e))
            residue = (4*residue_at_offset(offset/2)-residue_at_offset(offset))/3
            residue_errors.append(abs(1j*(w0/w1)**2*residue/off_diagonal-1))
    return result, r0[-1], max(residue_errors, default=0.)


def read(name):
    with (ROOT / "data" / name).open(newline="", encoding="utf-8-sig") as stream:
        return {float(row["epsilon"]): {k:float(v) for k,v in row.items()}
                for row in csv.DictReader(stream)}


def full_grid():
    spectra, fluxes = read("spectrum.csv"), read("fluxes.csv")
    rows = []
    for e, sp in spectra.items():
        fl = fluxes[e]
        w0 = complex(sp["w0_re"], sp["w0_im"])
        w1 = complex(sp["w1_re"], sp["w1_im"])
        slope = complex(sp["dw0_de_re"], sp["dw0_de_im"])
        coarse, _, _ = response(e, w0, w1, 30)
        fine, horizon0, resolvent_error = response(e, w0, w1, 42, test_resolvent=True)
        dmass, km, deps, ke = fine
        # HPHC time equals u at scri; v_adv=t_HPHC+2r_++4M log(r_+/M) on H+.
        delay = 2*(1+e) + 4*np.log1p(e)
        cut = np.exp(2*w0.imag*delay)
        tminus = complex(fl["T_minus_re"], fl["T_minus_im"])
        transfer_error = abs(horizon0*np.exp(1j*w0*delay)/((1+e)*tminus) - 1)
        x = -cut*fl["tail_M_H_cut"]
        de = -cut*fl["tail_epsilon_H_cut"]
        ks = (x*km + de*ke)/sp["kappa"]
        ks_coarse = (x*coarse[1] + de*coarse[3])/sp["kappa"]
        error = abs(ks_coarse-ks)/max(1e-30,abs(ks))
        assert max(abs(dmass+w0), abs(deps-slope)) < 2e-7, (e, dmass, deps)
        assert error < 2e-6 and resolvent_error < 2e-5, (e, error, resolvent_error)
        assert transfer_error < 2e-5, (e, transfer_error)
        rows.append(dict(epsilon=e, d_wrt_mass_error=abs(dmass+w0),
                         d_wrt_epsilon_error=abs(deps-slope),
                         slope_per_dlnM_re=km.real, slope_per_dlnM_im=km.imag,
                         slope_per_depsilon_re=ke.real, slope_per_depsilon_im=ke.imag,
                         k_frozen_tau_re=ks.real, k_frozen_tau_im=ks.imag,
                         k_frozen_tau_abs=abs(ks), coarse_fine_relative=error,
                         resolvent_relative_error=resolvent_error,
                         transmission_comparison_error=transfer_error,
                         v_minus_hphc=delay, tail_alignment_factor=cut))
        print(f"{e:g}  diagonal {abs(dmass+w0):.2g}, {abs(deps-slope):.2g}"
              f"  K*e^2 {ks*e*e:.7g}  refinement {error:.2g}", flush=True)
    with (ROOT / "data" / "frozen_response.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    full_grid()
