"""Direct 48-digit Gauss-function and finite-part quadrature at actual Kerr phases."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import mpmath as mp

from wave_map import MatchedWaveMap, write_table


def run(epsilon, reflect):
    model = MatchedWaveMap(2)
    m, delta = model.m, mp.mpf(str(model.delta))
    h = mp.mpf(".5")+mp.j*delta
    p, a, b, dh = 1-h, h-mp.j*m, 1-h-mp.j*m, 2*h-1
    cpol, cang = [mp.mpf(str(value)) for value in (model.cpolar,model.c0)]
    q = reflect*mp.power(-mp.j*m,1-2*h)*mp.gamma(dh)*mp.gamma(b)
    q *= mp.power(2*mp.mpf(epsilon),-dh)/(mp.gamma(-dh)*mp.gamma(a))

    def determinant(c):
        plus = mp.gamma(c)*mp.gamma(dh)*mp.rgamma(a)*mp.rgamma(c-b)
        minus = mp.gamma(c)*mp.gamma(-dh)*mp.rgamma(b)*mp.rgamma(c-a)
        return q*plus-minus

    def root(n):
        base = a-n
        return mp.findroot(determinant, (base,base+mp.mpc(".001",".002"))) if reflect else base

    c0,c1 = root(0),root(1)
    nu0 = mp.j*(c0-1)
    cc = 1-mp.j*(2*nu0-nu0.conjugate())
    roots,weights = mp.gauss_quadrature(22,"legendre")

    def integral(c):
        def smooth(u):
            t = 1-u
            parent = mp.hyp2f1(c0-a,b,c0,u)
            derivative = (c0-a)*b/c0*mp.hyp2f1(c0-a+1,b+1,c0+1,u)
            g = t*derivative-p*parent
            radial = u*g*g-mp.j*nu0*t*g*parent+(m*m*u+m*nu0*t)*parent*parent
            source = parent.conjugate()*(cang*radial+cpol*parent*parent)
            return t**(1-2*h) * mp.hyp2f1(c-a,b,c,u) * source

        zero,slope = smooth(0),mp.diff(smooth,0)
        value = 2**(-c)*zero/c + 2**(-c-1)*slope/(c+1)
        for start in range(0,56,2):
            for node,weight in zip(roots,weights):
                v = mp.exp(-(start+1+node))/2
                value += weight*(v**c*(smooth(v)-zero-slope*v) +
                          v*(1-v)**(c-1)*smooth(1-v))
        return value

    row = {"epsilon":epsilon, "q_multiplier":reflect, "decimal_digits":mp.mp.dps,
           "log_endpoint_cutoff":56, "gauss_nodes_per_segment":22}
    for label,c in (("pole",c1),("driver",cc)):
        direct = integral(c)
        endpoint = model.overlap_vertex(complex(c),complex(c0))
        row[label+"_quadrature_re"] = float(direct.real)
        row[label+"_quadrature_im"] = float(direct.imag)
        row[label+"_series_abs_difference"] = float(abs(direct-endpoint))
        row[label+"_series_rel_difference"] = float(abs(direct-endpoint)/abs(direct)) if reflect else ""
    return row


if __name__ == "__main__":
    mp.mp.dps = 48
    rows=[]
    for eps,reflection in (("1e-6",0),("1e-6",1),("1e-8",1)):
        row = run(eps,reflection)
        print(row,flush=True)
        rows.append(row)
    write_table("quadrature",rows)
