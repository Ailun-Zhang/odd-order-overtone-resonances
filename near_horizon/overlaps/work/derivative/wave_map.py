'Circularly polarized constant-curvature wave map, M=1 and ell=m=2.'
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import argparse
import csv
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SCALAR_KERR_DIR = (_RELEASE_ROOT / 'pair_and_models/scalar_kerr') / "work"
sys.path.insert(0, str(SCALAR_KERR_DIR / "matching"))

import numpy as np
from scipy import special as sp
from deep_multidomain import Domain
from kerr_scalar import angular
from leading_cycle import MatchedScalar, binomial_series, branch_product, product, term_integral


def angular_grid(m, size=9):
    ell = m + 2*np.arange(size)
    mu, weights = sp.roots_legendre(96)
    polar = np.arccos(mu)
    values, gradients = sp.sph_harm_y(ell[:, None], m, polar[None, :], 0., diff_n=1)
    return mu, 2*np.pi*weights, values.real, gradients[:, :, 0].real


def multiply_polynomial(series, linear):
    return np.convolve(series, linear)[:len(series)]


class MatchedWaveMap(MatchedScalar):
    def __post_init__(self):
        super().__post_init__()
        self.p = 1 - self.h
        mu, weights, basis, gradients = angular_grid(self.m)
        _, coeff = angular(self.m, self.m/2)
        y, dy = (coeff @ mat for mat in (basis, gradients))
        sin2 = 1-mu**2
        self.c0 = float((weights @ y**4).real)
        polar_term = dy**2 - self.m**2*(1-sin2/2)**2/sin2*y**2
        self.cpolar = float((weights @ (y**2*polar_term)).real)

    def overlap_vertex(self, target_c, c0):
        """FP integral after factoring the height, azimuth and t^(p+1)."""
        nu = 1j*(c0-1)
        parent_left, parent_right = self.frobenius(c0)
        target_left, target_right = self.frobenius(target_c)
        indices = np.arange(self.order+1)
        # g = (1-u) P'(u) - p P(u); the last truncated coefficient is
        # suppressed by 2^-order at the split. The order scan checks its size.
        g = -(self.p+indices)*parent_left
        g[:-1] += indices[1:]*parent_left[1:]
        uu, tt = [0, 1], [1, -1]
        differential = multiply_polynomial(product(g, g), uu)
        differential -= 1j*nu*multiply_polynomial(product(g, parent_left), tt)
        radial_potential = [self.m*nu, self.m**2-self.m*nu]
        differential += multiply_polynomial(product(parent_left, parent_left), radial_potential)
        source = self.c0*differential + self.cpolar*product(parent_left, parent_left)
        low = product(target_left, parent_left.conj(), source, binomial_series(1-2*self.h, self.order))
        answer = term_integral(low, target_c)

        # At u=1 both principal branches t^(s*D) are present, where t=1-u.
        right_g = {s:-(self.p+s*self.D+indices)*arr for s,arr in parent_right.items()}
        gg = branch_product([right_g, right_g])
        gp = branch_product([right_g, parent_right])
        pp = branch_product([parent_right, parent_right])
        right_source = {}
        for s in gg:
            radial = multiply_polynomial(gg[s], [1,-1])
            radial -= 1j*nu*multiply_polynomial(gp[s], [0,1])
            radial += multiply_polynomial(pp[s], [self.m**2, self.m*nu-self.m**2])
            right_source[s] = self.c0*radial + self.cpolar*pp[s]
        conjugated = {-s:arr.conj() for s,arr in parent_right.items()}
        combined = branch_product([target_right, conjugated, right_source])
        for s,series in combined.items():
            integrand = product(series, binomial_series(target_c-1, self.order))
            answer += term_integral(integrand, 2-2*self.h+s*self.D)
        return answer

    def response(self, epsilon, reflect=1.):
        if not 0. < epsilon < 1.:
            raise ValueError("The matched subextremal calculation requires 0 < epsilon < 1")
        if reflect == 0.:
            # The pole and drive coincide here. The beta identity gives R=0
            # and regularity gives DeltaZ=0. Keep the independently evaluated
            # raw overlap so its numerical cancellation is visible.
            nu0 = self.m - 1j*self.p
            return {"nu0":nu0, "nu1":nu0-1j, "detuning_nu":0j,
                    "numerator":self.overlap_vertex(self.a-1, self.a),
                    "R":0j, "DeltaZ":0j}
        q = reflect*self.fminus/self.fplus * np.exp(-self.D*np.log(2*epsilon))
        c0, c1 = (self.pole_c(n,q) for n in (0,1))
        nu0, nu1 = 1j*(c0-1), 1j*(c1-1)
        nuc = 2*nu0-nu0.conjugate()
        cc = 1-1j*nuc
        n0, _ = self.near_coeff(c0)
        n1, r1 = self.near_coeff(c1)
        nc, rc = self.near_coeff(cc)
        dprime = -1j*(q*n1*(sp.digamma(c1)-sp.digamma(c1-self.b))
                      - r1*(sp.digamma(c1)-sp.digamma(c1-self.a)))
        pref = abs(self.fplus)**2/(4*(1-2*self.h)*n0*abs(n0)**2)
        i1 = self.overlap_vertex(c1, c0)
        ic = self.overlap_vertex(cc, c0)
        return {"nu0":nu0, "nu1":nu1, "detuning_nu":nuc-nu1, "numerator":i1,
                "R":pref*i1/dprime, "DeltaZ":pref*(nuc-nu1)*ic/(q*nc-rc)}


class FullWaveMap(Domain):
    def compute_vertex(self, seeds):
        """Full Kerr, nonlinear profile fixed in scalar_kerr's regular (tau,psi) frame."""
        m, a, d, t = self.m, self.spin, self.gap, self.nodes
        nu0, nu1 = (self.center(seeds[key]) for key in ("nu0","nu1"))
        nuc = 2*nu0-nu0.conjugate()
        w0 = self.sync+self.kappa*nu0
        mu, weights, basis, gradients = angular_grid(m)
        _, b0 = angular(m,a*w0)
        y0, dy0 = b0 @ basis, b0 @ gradients
        sin2 = 1-mu**2
        angular0 = basis @ (weights*y0.conj()*y0**2)
        angular_grad = basis @ (weights*y0.conj()*(dy0**2-
                              ((a*w0)**2*sin2 + m*m/sin2)*y0**2))
        parent = self.homogeneous(nu0)
        parent_t = (parent.reshape(self.nb,-1) @ self.d.T * self.scale).ravel()
        deriv = parent+t*parent_t
        v = t/d
        # Contract Sigma*g^{ab} in the regular coordinates. Group the cross
        # term so its outer-endpoint limit is explicit, and use nu0 wherever
        # a near-horizon frequency subtraction would cancel digits.
        radial = v*v*(1-t)*deriv**2
        radial -= (2j*(w0*(1-t)*(2*v*v+v) - .5*nu0*t*v*v))*deriv*parent
        radial += v*v*(2*w0*(m*a + d*nu0 + 2*nu0*t))*parent**2
        radial *= parent.conj()
        polar = v*v*parent**2*parent.conj()

        # Independent source check, from (grad Z)^2 = Box(Z^2)/2.
        double_ell = 2*m + 2*np.arange(2*len(b0))
        double_basis = sp.sph_harm_y(double_ell[:,None],2*m,np.arccos(mu)[None,:],0.).real
        squared_coeff = double_basis @ (weights*y0**2)
        # The cos^2 term acts directly on the quadrature nodes at 2*omega0.
        doubled_angular = -(squared_coeff*double_ell*(double_ell+1)) @ double_basis
        doubled_angular += (2*a*w0)**2*mu**2*y0**2
        double_project = basis @ (weights*y0.conj()*doubled_angular)
        x = self.x
        field = (v*parent**2).reshape(self.nb,-1)
        field_dt = (field @ self.d.T)*self.scale
        field_d2t = (field @ self.d2.T)*self.scale**2
        w, eta, k = 2*w0, 2*nu0, 2*m
        p0 = 1-1j*eta
        p2 = p0-2*(2j*w-1)
        b = 2j*w*d+(4j*w-2-2j*w*d)*x+p2*x**2
        c = 1j*w*d-2j*w+2*w*d*eta+2*a*k*w-a*a*w*w + (4j*w-1)*p0*x
        d2square = ((1-x)*x*x*field_d2t - b*field_dt + c*field).ravel()

        def at(eta):
            mat, row_weights = self.pencil(eta)
            wt = self.sync+self.kappa*eta
            bt = angular(m,a*wt)[1]
            rhs = (bt@angular0)*radial+(bt@angular_grad)*polar
            double_rhs = .5*parent.conj()*v*((bt@angular0)*d2square +
                           (bt@double_project)*field.ravel())
            shape_error = np.max(abs(rhs-double_rhs))/np.max(abs(rhs))
            unit = np.zeros(self.shape[0],complex)
            unit[self.pivot]=1.
            source_jump = -self.jump(mat.solve(row_weights*rhs))
            alternative_jump = -self.jump(mat.solve(row_weights*double_rhs))
            return source_jump, self.jump(mat.solve(unit)), alternative_jump, shape_error

        def slope(step):
            return (self.jump(self.homogeneous(nu1+step))-self.jump(self.homogeneous(nu1-step)))/(2*step)
        derivative = (4*slope(.0001)-slope(.0002))/3
        numerator, _, alternative, shape_error = at(nu1)
        num_c, den_c, alt_c, shape_err_c = at(nuc)
        res = self.kappa*numerator/derivative
        dz = self.kappa*(nuc-nu1)*num_c/den_c
        return {"nu0":nu0, "nu1":nu1, "R":res, "DeltaZ":dz,
                "R_two_sources_rel":abs(alternative/numerator-1),
                "DeltaZ_two_sources_rel":abs(alt_c/num_c-1),
                "source_profile_rel_inf":max(shape_error,shape_err_c)}


def flatten(values, prefix=""):
    row = {}
    for key, value in values.items():
        if np.iscomplexobj(value):
            row[prefix+key+"_re"] = value.real
            row[prefix+key+"_im"] = value.imag
            row[prefix+key+"_abs"] = abs(value)
        else:
            row[prefix+key] = value
    return row


def write_table(name, rows):
    out = ROOT / "data" / ("derivative_" + name + ".csv")
    with out.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cycle",type=int,default=240,help="Number of matched phases")
    cli.add_argument("--degrees",nargs="+",type=int,default=[18,26])
    cli.add_argument("--eps",nargs="+",type=float,default=[1e-3,1e-5,1e-6,1e-8,1e-10])
    cli.add_argument("--repeat-from",type=float,default=1e-6,help="Use zero to skip same-phase repeats")
    cli.add_argument("--periods",type=int,default=3)
    args=cli.parse_args()
    model = MatchedWaveMap(m=2)
    fine = MatchedWaveMap(m=2,order=78)
    h0 = model.cpolar + model.c0*(model.m**2+model.p**2)
    pure = model.overlap_vertex(model.a-1,model.a)
    print(f"delta={model.delta:.12g}, |q|={abs(model.fminus/model.fplus):.12g}, "
          f"C0={model.c0:.12g}, Ctheta={model.cpolar:.12g}, H0={h0}, I(q=0)={pure}",flush=True)
    check = []
    values = list(args.eps)
    if args.repeat_from:
        values.extend(args.repeat_from*np.exp(-np.pi*np.arange(args.periods+1)/model.delta))
    for eps in sorted(set(values),reverse=True):
        match = model.response(eps)
        for degree in args.degrees:
            domain = FullWaveMap(eps, model.m, degree)
            exact = domain.compute_vertex(match)
            row = {"epsilon":eps,"phase_mod_2pi":(-2*model.delta*np.log(2*eps))%(2*np.pi),
                   "degree":degree,"subdomains":domain.nb,**flatten(exact),**flatten(match,"match_")}
            for name in ("R","DeltaZ"):
                row[name+"_match_rel"]=abs(exact[name]/match[name]-1)
            check.append(row)
            print(eps,degree,*[row[key] for key in ("R_abs","R_match_rel","DeltaZ_match_rel",
                                        "R_two_sources_rel","source_profile_rel_inf")],flush=True)
    write_table("full_kerr",check)
    if args.cycle:
        rows=[]
        for phi in 2*np.pi*np.arange(args.cycle)/args.cycle:
            eps = .5*np.exp(-phi/(2*model.delta))
            vals, other = model.response(eps), fine.response(eps)
            rows.append({"phase":phi,"epsilon_representative":eps,**flatten(vals),
                         "R_order_check_rel":abs(other["R"]/vals["R"]-1),
                         "DeltaZ_order_check_rel":abs(other["DeltaZ"]/vals["DeltaZ"]-1)})
        write_table("matched_cycle",rows)
        print("phase cycle",*[f"{key} {min(row[key] for row in rows):.10g}.."
              f"{max(row[key] for row in rows):.10g}" for key in ("R_abs","DeltaZ_abs","R_order_check_rel")])
    reflections = []
    for amplitude in (1.,.5,.25,.125,.0625,0.):
        obs=model.response(1e-6,reflect=amplitude)
        reflections.append({"q_multiplier":amplitude,"epsilon_phase":1e-6,
                           "q_abs":amplitude*abs(model.fminus/model.fplus),**flatten(obs)})
    write_table("reflection",reflections)


if __name__ == "__main__":
    main()
