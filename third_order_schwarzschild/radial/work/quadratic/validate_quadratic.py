"""Check direct coefficient forcing and the harmonic-normalized reference comparisons."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import json
from pathlib import Path

import mpmath as mp
import numpy as np
from numpy.polynomial import polynomial as P
from sympy.physics.wigner import wigner_3j

from solve_quadratic import DATA, HERE, complex_pair, radial_coefficients, scri_limit


def evaluate(terms, y):
    total = mp.mpc(0)
    for z in reversed(terms):
        total=total*y+z
    return total


def high_coeff(pair):
    def convert(x):
        import re
        return mp.mpf(re.sub(r"\x60[0-9.]*", "", x).replace("*^","e"))
    return mp.mpc(*(convert(x) for x in pair))


def write(name,rows):
    with (DATA/name).open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)


def main():
    mp.mp.dps=50
    baseline=list(csv.DictReader((HERE/'upstream'/'QuadraticRatio.csv').open()))
    refs=[]; residuals=[]
    for l,m in ((4,4),(2,0),(3,0),(4,0)):
        d=np.load(DATA/f'quadratic_master_{l}{m}.npz')
        conf=json.loads((DATA/f'quadratic_source_{l}{m}.json').read_text())
        w=d['omega'].item()
        a,b,c,den=radial_coefficients(l,w)
        u=d['average']
        cp=d['parent']
        cq=cp if m else cp.conj()
        t0,t1=(complex_pair(conf[k]) for k in ('tt0','tt1'))
        amp=sum(u) if m else scri_limit(u)
        ratio=t0+t1*amp
        ref=next(q for q in baseline if [int(q[k]) for k in (
                "l","l1","l2","n1","n2","p","p1","p2","mirror1","mirror2")]
                       ==[l,2,2,0,0,l%2,0,0,0,int(m==0)])
        factor=float(wigner_3j(2,2,l,2,m-2,-m))/(2 if m else 1)
        catalog=complex(float(ref['ReRatioNL']),float(ref['ImRatioNL']))*factor
        def add(name,refr,role):
            refs.append(dict(l=l,m=m,quantity="spherical strain ratio",reference=name,
                         computed_re=ratio.real,computed_im=ratio.imag,reference_re=refr.real,
                         reference_im=refr.imag,abs_difference=abs(refr-ratio),comparison=role))
        add('Bucciotti et al. QuadraticRatio.csv',catalog,
            "rounded independent radial computation" if m else "negative-axis boundary prescription unspecified")
        if m:
            add('Chen and Xie arXiv:2610.27048v2 Table II',.153122626964-.010443911003j,
                'independent high-precision benchmark in different method')
        coeffs=[([high_coeff(z) for z in h['num']],[high_coeff(z) for z in h['den']])
                for h in conf['coeffs']]
        for y in (.08,.22,.47,.68,.83,.91):
            z=mp.mpf(str(y))
            vals=[P.polyval(y,v) for v in (cp,P.polyder(cp),cq,P.polyder(cq))]
            full=sum(evaluate(p,z)/evaluate(q,z)*complex(vals[k//2])*complex(vals[2+k%2])
                     for k,(p,q) in enumerate(coeffs))
            assembled=P.polyval(y,d['source'])
            op=(P.polyval(y,a)*P.polyval(y,P.polyder(u,2))+
                P.polyval(y,b)*P.polyval(y,P.polyder(u))+
                P.polyval(y,c)*P.polyval(y,u))/P.polyval(y,den)
            residuals.append(dict(l=l,m=m,y=y,source_re=float(full.real),source_im=float(full.imag),
                    series_vs_direct=abs(assembled-complex(full)),ODE_abs_error=abs(op-complex(full))))
    write('quadratic_reference_comparison.csv',refs)
    write('quadratic_radial_residuals.csv',residuals)
    for k in ('series_vs_direct','ODE_abs_error'):
        print(k,max(z[k] for z in residuals))
    for x in refs: print(x['l'], x['m'], x['reference'],x['abs_difference'])


if __name__=='__main__':
    main()
