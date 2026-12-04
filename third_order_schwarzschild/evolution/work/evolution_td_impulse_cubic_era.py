"""An independent time-series continuation using a Hankel realization.

The inputs are real-time complex impulse samples. The Hankel sequence
contains integrals of exp(-s*u)*g(t+u) over short adjacent time panels. Its
z-transform at z=exp(s*h), analytically continued via a low-rank realization,
gives the physical Laplace transfer. Every rank is selected without target
amplitudes. Holdout error and rank/step variation expose unreliable estimates.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import warnings

import numpy as np
from scipy import linalg
from scipy.integrate import newton_cotes
from threadpoolctl import threadpool_limits

from evolution_td_cut import DATA, integrate_prompt, write


def analyze(path):
    with np.load(DATA/path) as archive:
        t=archive["times"]
        signal=archive["impulse_master"]
        s=complex(archive["s"])
        contact=complex(archive["contact_strain"])
        fac=complex(archive["master_to_strain"])
    coarse=np.isclose(t*4,np.round(t*4),atol=1e-12)
    tc=t[coarse]
    signal_coarse=signal[coarse]
    rows=[]
    base_name=path.removeprefix("linear_td_impulse_cubic_").removesuffix(".npz")
    for split in (0,4,8,12,16):
        early=t<=split
        prompt=0j if not split else integrate_prompt(t[early],
                      (np.exp(-s*t[early])*signal[early])[:,None],1)[0]
        y=signal_coarse[tc>=split]
        for h in (1.,2.):
            m=int(4*h)
            panelweights=newton_cotes(m,equal=1)[0]*.25*np.exp(-s*.25*np.arange(m+1))
            panels=np.lib.stride_tricks.sliding_window_view(y,m+1)[::m]@panelweights
            for span in (80,160,220):
                n=int(span/h)
                nrow=n//2
                H=np.lib.stride_tricks.sliding_window_view(panels[:n],nrow)
                u,sv,vh=linalg.svd(H[:-1],full_matrices=False)
                lag=u.T.conj()@H[1:]@vh.conj().T
                for cutoff in (1e-8,1e-10,1e-12,1e-13,1e-14):
                    rank=sum(sv>cutoff*sv[0])
                    diag=np.sqrt(sv[:rank])
                    a=lag[:rank,:rank]/diag[:,None]/diag[None,:]
                    ev=linalg.eigvals(a)
                    if max(abs(ev))>1+1e-9:
                        continue
                    b=diag*vh[:rank,0]
                    c=u[0,:rank]*diag
                    step=b
                    out=np.empty_like(panels)
                    for j in range(len(out)):
                        out[j]=c@step
                        step=a@step
                    err=abs(out-panels)/max(abs(panels))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore",linalg.LinAlgWarning)
                        inv=linalg.solve(np.eye(rank)-a*np.exp(-s*h),b)
                    z=contact+fac*(prompt+np.exp(-s*split)*(c@inv))
                    rows.append(dict(source=base_name,t_start=split,train_span=span,
                                     t_test_end=400,panel_width=h,svd_cutoff=cutoff,rank=rank,
                                     z_re=z.real,z_im=z.imag,train_err_over_peak=max(err[:n]),
                                     test_err_over_peak=max(err[n:]),max_discrete_mode_abs=max(abs(ev))))
    return rows


def main(paths,tag):
    rows=[]
    for path in paths:
        r=analyze(path)
        rows.extend(r)
        if r:
            def score(v):
                return max(v["train_err_over_peak"],v["test_err_over_peak"])
            best=min(r,key=score)
            print(path,"best",best["z_re"],best["z_im"],"score",score(best),"rows",len(r),flush=True)
    write(f"linear_td_impulse_cubic_era_{tag}.csv",rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",nargs="+")
    cli.add_argument("--tag",default="checks")
    opt=cli.parse_args()
    with threadpool_limits(1):
        main(opt.paths,opt.tag)
