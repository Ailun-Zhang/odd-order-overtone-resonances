"""Scri fits with all retarded radiative second-order initial data set to zero."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
from pathlib import Path
import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits
from evolution_td import W220
from ringdown_fit import temporal_filter,spectrum
from causal_fit import MIXED,design
from measure_cubic import DATA,write
from shift_filters import weights,apply


def inherited_frequencies(count):
    modes = []
    for ell in (2,3,4):
        for v in spectrum(ell,count):
            modes.extend([W220+v,W220-v.conjugate()])
            if ell==4:
                modes.extend([v-W220.conjugate(),-v.conjugate()-W220.conjugate()])
    return tuple(modes)


def one(path,template_path=None):
    results=[]
    modes=(44,20,30,40)
    with np.load(path) as f:
        t=f["t"]
        raw=f["H3_zero_second"]
        prepared=f["H3_prepared"]
        order=int(f["N"])
    # The numerical first-order output uses a unit Zerilli seed. Multiplying
    # the physical seed by 1/sqrt(6) and converting to strain cancels exactly.
    with np.load(DATA/f"quad_td_retarded_fields_N{order}.npz") as lower:
        t1,h1=lower["t"],lower["parent"][:,0]
    with np.load(template_path or path) as f:
        if len(f["t"])!=len(t) or np.max(abs(f["t"]-t))>1e-10:
            raise ValueError("Exchange templates and observed waveform need matching times")
        traces=np.stack([f[f"H3_cross_{k}"] for k in modes]).T
    return fit_series(t, raw, prepared, t1, h1, traces, path.name, (template_path or path).name)


def compact_refit(path):
    """Fit the identical null-infinity histories and independent exchange templates of S8."""
    with np.load(path, allow_pickle=False) as f:
        return fit_series(f["time"], f["strain"], f["prepared"], f["parent_time"], f["parent"], f["exchange"],
                          "causal_cascade_wave_real112source.npz", "causal_cascade_wave_real96.npz")


def fit_series(t,raw,prepared,t1,h1,traces,wave_name,template_name):
    results=[]
    modes=(44,20,30,40)
    dt=t[1]-t[0]
    for typ,degree,lag in (("chebyshev",0,2.),("chebyshev",12,2.5),("chebyshev",12,3.),
                ("chebyshev",14,2.5),("chebyshev",14,3.),("ridge",16,2.),("ridge",18,2.5)):
        if typ=="ridge":
            c,_,_=weights(MIXED,2,lag,degree,1e-8)
            filt=lambda y: apply(t,y,lag,c)
        else:
            filt=lambda y: temporal_filter(t,y,MIXED,degree,lag)
        tf,full=filt(raw)
        _,base=filt(prepared)
        _,templates=filt(traces)
        for model in ("prepared","raw","discrete_and_shifted_tail","free_exchange_amplitudes",
                      "one_exchange_amplitude","fixed_exchange"):
            for start in (4,6,8,10,12,14,16,18,20):
                ix=round(start/dt)
                for span in (18,24,30):
                    n=round(span/dt)+1
                    if ix+n>len(tf): continue
                    use=slice(ix,ix+n)
                    rel_time=tf[use]-start
                    y=base[use] if model=="prepared" else full[use]
                    if model=="fixed_exchange":
                        y=y-templates[use].sum(axis=1)
                    if model=="discrete_and_shifted_tail":
                        extra=inherited_frequencies(2)
                    else:
                        extra=()
                    a,_,_,_,det=design(MIXED,2,span,4,12.,0,2,extra,float(dt))
                    background=[]
                    if model=="discrete_and_shifted_tail":
                        # Parent-shifted real continua, the unshifted tail and DC.
                        tail=(16/(16+rel_time[:,None]))**np.arange(2,5)
                        for shift in (0.,W220,-W220.conjugate()):
                            background.extend((np.exp(-1j*shift*rel_time[:,None])*tail).T)
                        background.append(np.ones(n))
                    if model=="free_exchange_amplitudes":
                        background.extend(templates[use].T)
                    if model=="one_exchange_amplitude":
                        background.append(templates[use].sum(axis=1))
                    if background:
                        a=np.column_stack([a[:,:-1]]+background+[a[:,-1]])
                    norms=np.linalg.norm(a,axis=0)
                    coeff,_,rank,sv=linalg.lstsq(a/norms,y,cond=1e-13)
                    coeff/=norms
                    c3=coeff[-1]*np.exp(1j*MIXED*start)/det
                    aselect=(t1>=start)&(t1<=start+span)
                    tone=np.exp(-1j*W220*t1[aselect])
                    a0=np.vdot(tone,h1[aselect])/np.vdot(tone,tone)
                    z=c3/(abs(a0)**2*a0)
                    rel=np.linalg.norm(a@coeff-y)/np.linalg.norm(y)
                    row=dict(waveform=wave_name,templates=template_name,
                        model=model,filter=typ,start_M=start,span_M=span,
                        degree=degree,lag_M=lag,parent_re=a0.real,parent_im=a0.imag,
                        C_re=c3.real,C_im=c3.imag,z_re=z.real,z_im=z.imag,
                        rel_residual=rel,condition=sv[0]/sv[-1],rank=rank,ncol=len(coeff))
                    exchange=coeff[-5:-1] if model=="free_exchange_amplitudes" else [np.nan]*4
                    for k,c in zip(modes,exchange):
                        row[f"exchange{k}_re"]=np.real(c)
                        row[f"exchange{k}_im"]=np.imag(c)
                    results.append(row)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("files",nargs="+")
    p.add_argument("--templates",default=None)
    p.add_argument("--tag",default="full_cascade_fits")
    args=p.parse_args()
    rows=[]
    with threadpool_limits(1):
        for name in args.files:
            rows.extend(one(DATA/name,DATA/args.templates if args.templates else None))
    write(args.tag+".csv",rows)
