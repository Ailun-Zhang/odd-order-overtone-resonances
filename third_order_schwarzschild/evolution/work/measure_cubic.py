"""Evolve physical cubic gravity sources from initial data and fit the scri records."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.fft import dct
from numpy.polynomial import chebyshev as cheb
from threadpoolctl import threadpool_limits
from evolution_td import RWZGrid,W220
from ringdown_fit import fit, temporal_filter

DATA = Path(__file__).resolve().parents[1]/"data"


def write(name, rows):
    with (DATA/name).open("w",newline="",encoding="utf-8") as f:
        wr = csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


def interpolate_source(keys,sigma):
    co = dct(keys["R"],type=1)/(len(keys["R"])-1)
    co[[0,-1]] *= .5
    return cheb.chebval(1-2*sigma,co)


def waveform(keys,ell,order,amplitude,initial,method):
    t = np.arange(0.,104.01,.25)
    grid = RWZGrid(order,ell)
    x = grid.sigma
    w = complex(keys["w"])
    source = interpolate_source(keys,x)
    factor = amplitude**3 if ell==6 else abs(amplitude)**2*amplitude
    if initial=="pulse":
        envelope = .2*x*(1-x)*np.exp(-((x-.55)/.18)**2)
        state = ((1+.4j)*envelope,(-.2+.3j)*envelope)
    else:
        state = None
    master = grid.evolve(t,state,(source*factor,-1j*w),method=method)
    angular = np.sqrt((ell-1)*ell*(ell+1)*(ell+2))/2
    h3 = angular*(master+complex(keys["contact"])*factor*np.exp(-1j*w*t))
    linear = RWZGrid(order,2)
    p = linear.parent()*amplitude/np.sqrt(6)
    h1 = np.sqrt(6)*linear.evolve(t,(p,-1j*W220*p))
    return t,h3,h1


def main(args):
    wave_rows,fit_rows = [],[]
    for fname in args.sources:
        with np.load(DATA/fname) as f:
            keys = dict(f)
        ell = int(fname.split("_")[3][0])
        w = complex(keys["w"])
        for order in args.orders:
            for initial in args.initial:
                t,h3,h1 = waveform(keys,ell,order,args.amplitude,initial,args.method)
                spec = dict(channel=ell*11,source=fname,N=order,
                            initial=initial,integrator=args.method)
                wave_rows.extend(dict(**spec,tau=tt,h3_re=z.real,h3_im=z.imag,
                                      h1_re=a.real,h1_im=a.imag)
                                 for tt,z,a in zip(t,h3,h1))
                for degree in args.filters:
                    tt,filtered = temporal_filter(t,h3,w,degree,args.lag)
                    for span in args.spans:
                        for count in args.counts:
                            for start in args.starts:
                                sel = (t>=start)&(t<=start+span)
                                parent_tone = np.exp(-1j*W220*t[sel])
                                a0 = np.vdot(parent_tone,h1[sel])/np.vdot(parent_tone,parent_tone)
                                norm = a0**3 if ell==6 else abs(a0)**2*a0
                                output = fit(tt,filtered,w,ell,start,span,count)
                                amp = output.pop("C")
                                z = amp/norm
                                fit_rows.append(dict(**spec,start_M=start,span_M=span,
                                    qnm_pairs=count,filter_degree=degree,filter_lag_M=args.lag,
                                    parent_re=a0.real,parent_im=a0.imag,C_re=amp.real,C_im=amp.imag,
                                    z_re=z.real,z_im=z.imag,**output))
    write(args.tag+"_strain.csv",wave_rows)
    write(args.tag+"_fits.csv",fit_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources",nargs="+")
    p.add_argument("--orders",type=int,nargs="+",default=[32,48,64])
    p.add_argument("--starts",type=float,nargs="+",default=list(range(2,31,2)))
    p.add_argument("--spans",type=float,nargs="+",default=[20,28,36])
    p.add_argument("--counts",type=int,nargs="+",default=[3,4,5])
    p.add_argument("--filters",type=int,nargs="+",default=[0,4,8,12])
    p.add_argument("--lag",type=float,default=2.)
    p.add_argument("--initial",nargs="+",choices=["zero","pulse"],default=["zero"])
    p.add_argument("--amplitude",type=complex,default=1.+0j)
    p.add_argument("--method",choices=["expm","dop853"],default="expm")
    p.add_argument("--tag",default="cubic_td")
    with threadpool_limits(1):
        main(p.parse_args())
