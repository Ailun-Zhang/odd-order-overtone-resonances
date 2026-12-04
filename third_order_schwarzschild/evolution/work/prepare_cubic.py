"""Forecast the smooth part of the cubic Cauchy data from early interior records.

No cubic endpoint, outgoing solution or comparison constant enters.  A second
forward IVP measures the remaining mixed tone in a late Bondi trace.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
from functools import lru_cache
import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy import linalg
from threadpoolctl import threadpool_limits
from evolution_td import W220,RWZGrid
from measure_cubic import DATA,write,interpolate_source
from causal_fit import manufactured
from ringdown_fit import fit,temporal_filter


@lru_cache(maxsize=8)
def launches(order,ell,s):
    grid = RWZGrid(order,ell)
    x = grid.sigma
    n = len(x)
    # Withhold both endpoints and the first and last few nodes from preparation.
    ix = np.where((x>.025)&(x<.975))[0]
    basis = cheb.chebvander(2*x-1,32)
    trial = np.vstack([basis,s*basis])
    t = np.array([1.,2.,4.,6.])
    a = np.vstack([(np.exp(s*tt)*basis-
                    linalg.expm(grid.generator*tt)[:n] @ trial)[ix] for tt in t])
    return grid,ix,t,basis,a


def main(args):
    rows,checks,records = [],[],[]
    for src in args.sources:
        if src=="manufactured":
            keys = manufactured(RWZGrid(80).sigma)
        else:
            with np.load(DATA/src) as ff:
                keys = dict(ff)
        w,ell = complex(keys["w"]),int(keys["ell"])
        s = -1j*w
        factor = np.sqrt((ell-1)*ell*(ell+1)*(ell+2))/2
        for order in args.orders:
            g,ix,times,basis,mat = launches(order,ell,s)
            force = interpolate_source(keys,g.sigma)
            interior = g.evolve(times,drive=(force,s),full=True)[:,ix].ravel()
            for degree in args.degrees:
                phi = basis[:,:degree+1]
                a = mat[:,:degree+1]
                coef,_,rank,sv = linalg.lstsq(a,interior,cond=3e-13)
                u = phi@coef
                tag = dict(source=src,channel=11*ell,N=order,prep_degree=degree)
                checks.append(dict(**tag,condition=sv[0]/sv[-1],rank=rank,
                                   early_interior_residual=np.linalg.norm(a@coef-interior)/np.linalg.norm(interior),
                                   initial_H_re=(factor*(u[0]+keys["contact"])).real,
                                   initial_H_im=(factor*(u[0]+keys["contact"])).imag))
                t = np.arange(0.,90.01,.25)
                for strength in args.strengths:
                    h = g.evolve(t,(strength*u,strength*s*u),drive=(force,s))
                    wave = factor*(h+keys["contact"]*np.exp(s*t))
                    record = dict(**tag,prepared_fraction=strength)
                    records += [dict(**record,tau=time,H_re=z.real,H_im=z.imag) for time,z in zip(t,wave)]
                    for d in args.filters:
                        tf,y = temporal_filter(t,wave,w,d,2.)
                        for length in (20,28):
                            for n in (3,4):
                                for start in (2,4,6,8,10,12,14,16,18):
                                    out = fit(tf,y,w,ell,start,length,n)
                                    z = out.pop("C")
                                    rows.append(dict(**record,filter_degree=d,start_M=start,
                                                 span_M=length,qnm_pairs=n,z_re=z.real,z_im=z.imag,**out))
    write(args.tag+"_fits.csv",rows)
    write(args.tag+"_data.csv",checks)
    write(args.tag+"_strain.csv",records)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources",nargs="+")
    p.add_argument("--orders",nargs="+",type=int,default=[40,64,80])
    p.add_argument("--degrees",nargs="+",type=int,default=[8,12,16,20,24,28])
    p.add_argument("--strengths",nargs="+",type=float,default=[1.])
    p.add_argument("--filters",nargs="+",type=int,default=[0,4,8])
    p.add_argument("--tag",default="cubic_td_prepared")
    with threadpool_limits(1):
        main(p.parse_args())
