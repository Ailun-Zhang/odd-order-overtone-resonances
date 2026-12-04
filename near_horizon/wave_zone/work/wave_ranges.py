"""Linearity test of the retarded master integral. Partition its already
projected RHS by real radius. Each partial RHS is a radial diagnostic; it is
not a separately conserved stress. Leave both endpoint boundary conditions
unchanged. A smooth taper is one below R/2 and zero above R.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv,sys
from neutral import np,HERE,run,mesh,solve_panels

def go(e):
    n,cut=18,24.
    md,ab,interior,cf=run(e,n,36,"pole",cut,1+np.sqrt(e),123.,7,70.,
                             "ranges_baseline_%.8f.csv"%e)
    W=2j*md.w.imag; sig=abs(W); t,d=mesh(n)
    def panel(a,b):
        return a+(b-a)*(1+t)/2,2*d/(b-a)
    with (HERE/("ranges_baseline_%.8f.csv"%e)).open() as stream:
        base={int(v["L"]):v for v in csv.DictReader(stream) if v["r"]=="2.0" and float(v["angle"])>0}
    for cutoff_name,R in (("fixed",cut),("0.3/sigma",.3/sig),("1/sigma",1/sig),
                          ("2/sigma",2/sig),("3/sigma",3/sig)):
        def weight(r):
            u=np.clip(2*r/R-1,0.,1.)
            return 1-u**3*(10-15*u+6*u*u)
        pieces=[(r,D,s*weight(r)[:,None]) for r,D,s in interior]
        if R>cut:
            ends={cut,R,R/2}
            r0=cut
            while 1.8*r0<R:
                r0*=1.8;ends.add(r0)
            ends=sorted(ends)
            for a,b in zip(ends,ends[1:]):
                r,D=panel(a,b)
                s=np.polynomial.polynomial.polyval(cut/r,cf).T/r[:,None]
                pieces.append((r,D,s*weight(r)[:,None]))
        ray=np.exp(1j*np.deg2rad(123.))
        dist=[0.,R*.4]
        while dist[-1]*sig<70:dist.append(1.8*dist[-1])
        for a,b in zip(dist,dist[1:]):
            r,D=panel(R+a*ray,R+b*ray)
            pieces.append((r,D,np.zeros((n,2))))
        for k,L in enumerate((2,4)):
            vals,err,far,df=solve_panels(pieces,k,W,e,ab[k][0],(2.,))
            ref=complex(float(base[L]["re"]),float(base[L]["im"]))
            farref=complex(float(base[L]["scri_re"]),float(base[L]["scri_im"]))
            yield (e,L,cutoff_name,R,sig*R,abs(vals[0]-ref)/abs(ref),
                         (far/farref).real,(far/farref).imag,df/abs(far))

if __name__=="__main__":
    e=float(sys.argv[1])
    with (HERE/("wave_ranges_%.8f.csv"%e)).open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow("eps L cutoff R sigmaR relative_change_at_2 scri_fraction_re scri_fraction_im scri_extrap_rel".split())
        for row in go(e): out.writerow(row);print(*row,flush=True)
