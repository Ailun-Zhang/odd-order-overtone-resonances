"""Construct regular Einstein drives in the 22 and 66 channels from TD quadratic data.

The lower-mode projections are consumed as unit-parent-master amplitudes, with
time origin zero in the Schwarzschild hyperboloidal chart.  The emitted source
uses unit first-order strain and the divided-pencil normalization in evolution_td.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial import polynomial as poly

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"
sys.path.insert(0,str(HERE/"cubic_tensor"))
import radial_fields
from bondi import LaurentSphere, cubic_asymptotics, rate, KC
from coupled_metric import DRIVE, OMEGA
from phase_source import Grid, coefficients
from same_sign import highest, pen, scri_data
from scri_endpoint import endpoint


def read_endpoints(path, order, lip):
    with Path(path).open() as f:
        rows=[r for r in csv.DictReader(f) if int(r["N"])==order]
    # Several lower shooting durations/angles may be present at one order.
    # Prefer the central contour and the longer of its two short time probes.
    if len(rows)>4:
        selected=[]
        for key in sorted({(int(r["ell"]),int(r["m"])) for r in rows}):
            candidates=[r for r in rows if (int(r["ell"]),int(r["m"]))==key]
            selected.append(min(candidates,key=lambda r:(
                abs(float(r["r_abs_angle_deg"])-(0 if key[1] else 93)),
                abs(float(r["duration_M"])-.01))))
        rows=selected
    if len(rows)!=4:
        raise ValueError(f"Need four projected endpoints at resolution {order}, found {len(rows)}")
    def endpoint_values(end):
        s=("master_" if lip=="median" else lip+"_r_master_")+end
        return {(int(r["ell"]),int(r["m"])):
                complex(float(r[s+"_re"]),float(r[s+"_im"]))/6 for r in rows}
    return endpoint_values("horizon"),endpoint_values("scri")


def pencil(x,g,gp,gpp,w=DRIVE):
    v=(6+3*x+2.25*x*x+.5625*x**3)/(1+.75*x)**2
    return (x*x*(1-x)*gpp+(2*x-3*x*x-4j*w*(1-2*x*x))*gp+
            (8j*w*x+16*w*w*(1+x)-v)*g)


def mixed_scri_pen(x,co):
    value=0j
    for j,c in co.items():
        g=c*(2/x)**j
        value+=pencil(x,g,-j*g/x,j*(j+1)*g/x**2)
    return value


def horizon_pen(x,k):
    y=1-x
    return pencil(x,-k*x/y,-k/y**2,-2*k/y**3)


class Source:
    def __init__(self,ell,stage,scri_values,angles=10,rho=.023):
        self.ell,self.stage,self.angles=ell,stage,angles
        if ell==6:
            self.co,self.contact,self.outer=scri_data(scri_values,radial_fields.counterterms(),rho,16)
        else:
            s=LaurentSphere(rho,56,14,parent_degree=18,second_degree=13)
            s.quadratic_scri=scri_values
            s.counterterms=radial_fields.counterterms()
            z=cubic_asymptotics(s,True)
            f=z["shift"]*s.f**(-4*rate(KC))
            self.co={j:s.coeff(f,-j) for j in range(4)}
            self.contact=z["contact"]
            reg=endpoint(s,z,{-j:c for j,c in self.co.items()})
            self.outer=np.array([s.coeff(reg,k)/2**k for k in range(11)])
        radius=.23
        t=np.exp(2j*np.pi*np.arange(72)/72)
        g,raw=self.batch(np.array([0.]),np.array([radius]),t)
        x=1-g.y
        self.k=0j
        if ell==2:
            self.k=np.fft.fft(raw)[-2]*radius**2/(len(raw)*(1+4j*DRIVE))
        hor=raw+self.scri_pen(x)+horizon_pen(x,self.k)
        self.inner=np.fft.fft(hor)[:20]/(len(hor)*radius**np.arange(20))

    def scri_pen(self,x):
        return pen(x,self.co) if self.ell==6 else mixed_scri_pen(x,self.co)

    def batch(self,centers,radii,t):
        rt=radii[:,None]*t[None,:]
        ks=np.fft.fftfreq(len(t),d=1/len(t))
        def derivative(v):
            z=np.asarray(v).reshape(-1,len(t))
            spectrum=np.fft.fft(z,axis=1)*ks
            interior=centers!=0
            # All interior metric germs are holomorphic on their local disk.
            # Only the horizon Laurent ring can contain negative powers.
            spectrum[np.ix_(interior,(ks<0)|(ks>12))]=0
            return (np.fft.ifft(spectrum,axis=1)/rt).ravel()
        g=Grid((centers[:,None]+rt).ravel(),derivative)
        radial_fields.ACTIVE=self.stage
        self.stage.rings(centers,radii,t)
        val=highest(g,self.angles) if self.ell==6 else coefficients(g,self.angles)[0]
        return g,val

    def __call__(self,sigma,points=28,step=.27,batch=3,scri_cut=.038,horizon_cut=.15,
                 blend_half_width=.005):
        sig=np.asarray(sigma)
        out=np.zeros(sig.shape,complex)
        hor=abs(1-sig)<horizon_cut
        scri=abs(sig)<max(0,scri_cut-blend_half_width)
        out[hor]=poly.polyval(1-sig[hor],self.inner)
        out[scri]=poly.polyval(sig[scri],self.outer)+horizon_pen(sig[scri],self.k)
        middle=np.flatnonzero(~(hor|scri))
        t=np.exp(2j*np.pi*np.arange(points)/points)
        for j in range(0,len(middle),batch):
            ii=middle[j:j+batch]
            y=1-sig[ii]
            rad=step*np.minimum.reduce([abs(y),abs(1-y),1-abs(y)])
            if np.min(rad)<=1e-8:
                raise ValueError("Keep interior Cauchy disks inside |y|<1")
            grid,raw=self.batch(y,rad,t)
            x=1-grid.y
            v=raw+self.scri_pen(x)+horizon_pen(x,self.k)
            out[ii]=v.reshape(len(ii),-1).mean(axis=1)
        if blend_half_width:
            overlap=(~scri)&(abs(sig)<scri_cut+blend_half_width)
            x=sig[overlap]
            a=(abs(x)-scri_cut+blend_half_width)/(2*blend_half_width)
            w=a**3*(10-15*a+6*a*a)
            outer=poly.polyval(x,self.outer)+horizon_pen(x,self.k)
            out[overlap]=w*out[overlap]+(1-w)*outer
        return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoints",type=Path,default=DATA/"quad_td_projected_endpoints.csv")
    p.add_argument("--lower-order",type=int,default=72)
    p.add_argument("--lip",choices=("median","upper","lower"),default="median")
    p.add_argument("--order",type=int,default=64)
    p.add_argument("--ell",type=int,choices=(2,6),default=6)
    p.add_argument("--angles",type=int,default=10)
    p.add_argument("--points",type=int,default=28)
    p.add_argument("--step",type=float,default=.27)
    p.add_argument("--rho",type=float,default=.023)
    p.add_argument("--scri-cut",type=float,default=.038)
    p.add_argument("--blend-half-width",type=float,default=.005)
    p.add_argument("--close44",action="store_true",
                   help="Use the real-waveform horizon fit to predict its outgoing 44 constant")
    p.add_argument("--tag",default="")
    opt=p.parse_args()
    horizon,scri=read_endpoints(opt.endpoints,opt.lower_order,opt.lip)
    subset={(4,4):horizon[4,4]} if opt.ell==6 else horizon
    stage=radial_fields.Stage(subset)
    original44=scri[4,4]
    if opt.close44:
        from cubic_td_closure import asymptotic
        mode=stage.modes[4,4]
        x0=.008
        u=mode.amplitude(1-x0)[0]
        baseline=poly.polyval(x0,asymptotic(mode,original44))
        du=poly.polyval(x0,asymptotic(mode,original44+1))-baseline
        scri[4,4]=original44+(u-baseline)/du
    source=Source(opt.ell,stage,scri,opt.angles,opt.rho)
    x=(1-np.cos(np.pi*np.arange(opt.order+1)/opt.order))/2
    R=source(x,points=opt.points,step=opt.step,scri_cut=opt.scri_cut,blend_half_width=opt.blend_half_width)
    out=DATA/f"cubic_td_source_{opt.ell}{opt.ell}_N{opt.order}{opt.tag}.npz"
    np.savez_compressed(out,sigma=x,R=R,contact=source.contact,
                        w=DRIVE if opt.ell==2 else 3*OMEGA,ell=opt.ell,
                        scri_counter=[source.co[j] for j in range(4)],horizon_counter=source.k,
                        scri_series=source.outer,horizon_series=source.inner,
                        h2_sphere=[horizon[k] for k in sorted(horizon)],
                        scri_h2=[scri[k] for k in sorted(scri)],lower_order=opt.lower_order,
                        lip=opt.lip,angles=opt.angles,points=opt.points,step=opt.step,
                        scri_cut=opt.scri_cut,blend_half_width=opt.blend_half_width,
                        original44_scri=original44,close44=opt.close44)
    print(out.name,"contact",source.contact,"R endpoints",R[[0,-1]],"k_H",source.k,flush=True)


if __name__=="__main__":
    main()
