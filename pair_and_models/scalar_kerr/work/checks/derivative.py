"""Covariant derivative vertex. Compare the metric contraction to the field-redefinition identity.

python -B work/checks/derivative.py --spins 0 .5 .7 .9 .99 .999 --degree 128
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import math
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
import numpy as np
from numpy.polynomial.chebyshev import chebadd, chebder, chebmul
from scipy import special
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work" / "solver"))
sys.path.insert(0, str(ROOT / "work" / "scans"))
from kerr_scalar import Solver, angular, angular_basis
from run_scans import analyze, ccols, scan, to_csv


def multiply(*factors):
    result = factors[0]
    for factor in factors[1:]:
        result = chebmul(result, factor)
    return result


def add(*terms):
    result = terms[0]
    for term in terms[1:]:
        result = chebadd(result, term)
    return result


class DerivativeSource:
    def __init__(self, model):
        self.model = model
        self.poles = model.poles
        self.omega_c = model.omega_c
        a, m, d, rp = model.a, model.m, model.d, model.rp
        x = self.x = np.array([.5,.5])
        p = self.p = np.array([.5,-.5])
        w0 = self.poles[0]
        # Physical scalar radial field is (p/d)*u. P is the reduced field
        # of the cubic particular divided by 6, with three permutations.
        u = model.u0_coeff
        self.particular = .5*multiply(p/d, p/d, u, u, u.conj())
        self.particular_x = 2*chebder(self.particular)
        _, _, basis, mu, weights = angular_basis(m, model.angular_size)
        _, b = angular(m, a*w0, model.angular_size)
        ell = m + 2*np.arange(model.angular_size)
        _, dspherical = special.sph_harm_y(ell[:,None], m, np.arccos(mu)[None,:], 0., diff_n=1)
        S = b @ basis
        S_mu = -(b @ dspherical[..., 0]) / np.sqrt(1-mu**2)
        # Sigma g^IJ in Chebyshev space avoids creating a grid-scale noise floor by DCT.
        gxx = multiply(x,p,p)
        gxt = add((2*rp/d)*multiply(p,p), -multiply(x, add([d],2*p)))
        gxj = (a/d)*multiply(p,p)
        gtt_r = add([-8*rp],-16*rp*p/d)
        gtj = -a*add([1.],4*p/d)
        v = multiply(p/d,u)
        vx = 2*chebder(v)
        self.metric_terms = []
        for both_positive in (True, False):
            # A is positive in both terms. B and the undifferentiated spectator
            # account for bar(f)(grad f)^2 + 2 f (grad f . grad bar(f)).
            vb, vbx, spectator = (v,vx,u.conj()) if both_positive else (v.conj(),vx.conj(),2*u)
            ta, ja = -1j*w0, 1j*m
            tb, jb = (ta,ja) if both_positive else (ta.conjugate(),ja.conjugate())
            pair = multiply(v,vb)
            metric = add(multiply(gxx,vx,vbx),
                         multiply(gxt,add(tb*multiply(vx,vb),ta*multiply(v,vbx))),
                         multiply(gxj,add(jb*multiply(vx,vb),ja*multiply(v,vbx))),
                         ta*tb*multiply(gtt_r,pair),(ta*jb+ja*tb)*multiply(gtj,pair))
            sb, sb_mu, ss = (S,S_mu,S.conj()) if both_positive else (S.conj(),S_mu.conj(),S)
            angular_rest = ss*(a*a*(1-mu**2)*ta*tb*S*sb+ja*jb*S*sb/(1-mu**2)
                               + (1-mu**2)*S_mu*sb_mu)
            self.metric_terms.append((model.proj0, model.convert_rhs(multiply(spectator,metric))))
            self.metric_terms.append((basis @ (weights*angular_rest),
                                      model.convert_rhs(multiply(spectator,pair))))

    def contracted(self, w):
        m = self.model
        A, b = angular(m.m, m.a*w, m.angular_size)
        f = sum((b @ moment)*term for moment,term in self.metric_terms)
        return np.sum(spsolve(m.operator(w,A),f))

    def z(self, w, vertex="derivative"):
        """Exact divided difference of the full quadratic pencil on the particular."""
        m = self.model
        A, b = angular(m.m, m.a*w, m.angular_size)
        wm = (w + self.omega_c)/2
        sp = 2*m.rp/m.d
        sig = (2*m.rp*wm-m.a*m.m)/m.d
        x, p = self.x, self.p
        bp = add(-2j*sp*multiply(p,p), 2j*multiply(x,add([m.d],2*p)))
        cp = add([1j*m.d+2j+4*m.d*(sig+wm*sp)+2*m.a*m.m-2*m.a**2*wm],
                 -4j*add(x,2j*sig*p), -(4j*wm-1)*2j*sp*p)
        rhs = add((b@m.proj0)*add(multiply(bp,self.particular_x),multiply(cp,self.particular)),
                  (2*m.a**2*wm)*(b@m.proj2)*self.particular)
        return (self.omega_c-w)*np.sum(spsolve(m.operator(w,A),m.convert_rhs(rhs)))


def run(spins, degree, m, directory):
    summary = []
    for a in spins:
        model = Solver(a, N=degree, m=m)
        source = DerivativeSource(model)
        rows = scan(source, a, [1], m, "derivative", degree)
        slug = np.format_float_positional(a, trim="-").replace(".", "p")
        archive = directory / f"m{m}_derivative_a{slug}_N{degree}.csv"
        _, metrics = analyze(rows, 1)
        roots = model.poles
        offsets = [complex(r["omega_re"],r["omega_im"]) for r in rows if r["sample"] == "circle"]
        q = np.array(offsets) - roots[1]
        raw = np.array([source.contracted(w) for w in offsets])
        predicted = np.array([source.z(w) for w in offsets])
        Rraw = (q*raw).mean()
        zn = source.contracted(source.omega_c)
        R = complex(metrics["residue_re"], metrics["residue_im"])
        for row, val in zip((r for r in rows if r["sample"] == "circle"), raw):
            row.update(ccols("metric_z", val))
        rows[0].update(ccols("metric_z", zn))
        to_csv(archive, rows)
        summary.append(dict(m=m, chi=a, epsilon=math.sqrt((1-a)*(1+a)), degree=degree,
                            **ccols("frozen_residue", R), abs_frozen_residue=abs(R),
                            **ccols("metric_circle_residue", Rraw),
                            metric_vs_secant_residue_rel=abs(R-Rraw)/abs(R),
                            circle_vs_fit_rel=metrics["circle_diameter_residue_rel"],
                            metric_vs_secant_circle_rel=np.linalg.norm(raw-predicted)/np.linalg.norm(predicted),
                            exact_physical_z=0, exact_physical_delta_z=0,
                            **ccols("metric_physical_z", zn),
                            metric_physical_norm_over_typical_circle=abs(zn)/(np.linalg.norm(raw)/np.sqrt(len(raw))),
                            frozen_R_over_gamma1=abs(R)/(-roots[1].imag)))
        print(f"m={m} a={a:.12g} |R_frozen|={abs(R):.9g} metric agreement "
              f"{summary[-1]['metric_vs_secant_residue_rel']:.2g}; |z_metric(physical)|={abs(zn):.3g}", flush=True)
    to_csv(directory / f"m{m}_derivative_summary_N{degree}.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spins", type=float, nargs="+", required=True)
    parser.add_argument("--degree", type=int, default=128)
    parser.add_argument("--m", type=int, default=2)
    args = parser.parse_args()
    run(args.spins, args.degree, args.m, ROOT/"data"/"derivative_scans")
