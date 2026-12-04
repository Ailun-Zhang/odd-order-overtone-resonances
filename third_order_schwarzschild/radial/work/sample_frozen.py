"""Real-axis source samples and sensitivity to source representation in the radial solve."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import numpy as np
from scipy.fft import dct
from numpy.polynomial import polynomial as poly
from numpy.polynomial import chebyshev as cheb
import sys
from coupled_metric import HERE, write_table, DATA, DRIVE
from frozen_source import regular_on_grid, horizon_series, scri_series, parameters
from phase_source import interval
sys.path.insert(0,str(HERE/"resolvent"))
from zerilli import Resolvent, nodal_to_cheb


class SampledSource:
    def __init__(self,n,angle,scri_limit):
        self.horizon=horizon_series(radius=.26,n=100,angular=angle,terms=23)
        self.edges=np.array([scri_limit,.035,.055,.09,.16,.27,.42,.57,.72,.86])
        self.patches=[]
        for a,b in zip(self.edges,self.edges[1:]):
            margin=min((b-a)*.4,a*.29,(1-b)*.3)
            lo,hi=a-margin,b+margin
            grid=interval(1-hi,1-lo,n)
            data=regular_on_grid(grid,angle)
            # Retain only the central part of the differentiating panel.
            x=(2*(1-grid.y)-lo-hi)/(hi-lo)
            mask=(1-grid.y>=a-.04*(b-a)) & (1-grid.y<=b+.04*(b-a))
            xx=(lo+hi+(hi-lo)*x[mask]-a-b)/(b-a)
            self.patches.append(cheb.chebfit(xx,data[mask],min(len(xx)-2,14)))

    def __call__(self,sigma):
        s=np.asarray(sigma)
        out=np.empty_like(s,dtype=complex)
        for j,(a,b) in enumerate(zip(self.edges,self.edges[1:])):
            take=(s>=a)&(s<b)
            out[take]=cheb.chebval((2*s[take]-a-b)/(b-a),self.patches[j])
        low=s<self.edges[0]
        out[low]=scri_series(s[low])
        high=s>=self.edges[-1]
        out[high]=poly.polyval(1-s[high],self.horizon)
        return out


def main():
    g=Resolvent(ell=2,parity='even',order=176)
    modes=[g.spectral_pole(w) for w in (.37367-.08896j,.34671-.27391j,.30105-.47828j)]
    samples=[]; checks=[]
    for n,angle,cut in [(26,9,.018),(34,11,.021),(38,14,.024)]:
        obj=SampledSource(n,angle,cut)
        x=g.sigma
        s=obj(x)
        for xx,ss in zip(x,s):
            samples.append(dict(sigma=xx,S_re=ss.real,S_im=ss.imag,n_radial=n,n_angular=angle,
                                use="real_axis_interpolation_control_only"))
        c=nodal_to_cheb(s*(1+.75*x)**2)
        for degree in [20,24,28,32,36,40,44,48,52,56,60,68,76,88,104,128,160]:
            rhs=g.weighted_chebyshev_rhs(c[:degree+1])
            z=np.sqrt(6)*(g.outgoing(DRIVE,rhs)+parameters()[1])
            residues=np.sqrt(6)*np.array([g.algebraic_residue(w,rhs) for w in modes])
            pole=residues[1]/(DRIVE-modes[1])
            row=dict(n_radial=n,n_angular=angle,fit_degree=degree,z_re=z.real,z_im=z.imag,
                     use="rejected_unstable_real_nodal_source_inversion",
                     pole_fraction=abs(pole)/(abs(pole)+abs(z-pole)),last_coefficient=abs(c[degree]))
            for j,r in enumerate(residues):
                row[f"R{j}_re"]=r.real;row[f"R{j}_im"]=r.imag
            checks.append(row)
        print(n,[(r['fit_degree'],complex(r['z_re'],r['z_im']),r['pole_fraction']) for r in checks[-17::3]])
    write_table("cubic_frozen_source_nodes.csv",samples)
    write_table("cubic_real_axis_diagnostics.csv",checks)


if __name__=="__main__":
    main()
