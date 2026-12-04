"""Map CCE strain to a remnant superrest frame using scri's Bondi charge solver.

One small native input slice determines the transformation from the five Weyl
scalars and strain. The resulting BMS element is applied to the ringdown
strain, retaining all modes to ell=8. scri calls a verified angular projection
backend in this process on Windows.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import csv
import json
import sys
import gc
from pathlib import Path

from decode import ROOT, RAW, OUT, rpx, save_variant
import angular_quadrature as quadrature
sys.modules["spinsfast"] = quadrature
import numpy as np
import scri
import spherical_functions as sf
import quaternion
from scipy.interpolate import CubicSpline
from threadpoolctl import threadpool_limits

FIELDS = {"h": ("rhOverM", 0.5), "psi0": ("r5Psi0OverM3", 2.), "psi1": ("r4Psi1OverM2",-np.sqrt(2)),
          "psi2": ("r3Psi2OverM",1.), "psi3": ("r2Psi3",-1/np.sqrt(2)), "psi4": ("rMPsi4",.5)}


def read_modes(path, filetag, md, tp, lev, radius):
    file = path / f"{FIELDS[filetag][0]}_BondiCce_{radius}.h5"
    # Convert the representation to inertial only on the subinterval of interest.
    w = rpx.load(file, transform_to_inertial=False, metadata=md, ignore_validation=False,drop_times_before="begin")
    if filetag=="h":
        # Retain the full native time sampling for the subsequent waveform transform.
        span = [tp-60, tp+295]
        lo,hi = np.searchsorted(w.t,span)
        inds = slice(lo,hi)
    else:
        # The Weyl scalars are only used in the late, nearly stationary interval.
        lo,hi = np.searchsorted(w.t, [tp+80,tp+282])
        inds=slice(lo,hi,10)
    z=w[inds]
    if z.frame.shape[0] != z.n_times:
        z._metadata["frame"]=w.frame[inds]
    it=z.to_inertial_frame()
    t=np.asarray(it.t).copy()
    values=it.ndarray.copy()
    del w,z,it
    gc.collect()
    return t,values,file


def angles_test():
    rng=np.random.default_rng(22305)
    max_rt=max_synth=0.
    for s in (-2,-1,0,1,2):
        a = rng.normal(size=(3,81))+1j*rng.normal(size=(3,81)); a[:,:s*s]=0
        g=quadrature.salm2map(a,s,8,17,17)
        max_rt=max(max_rt,np.max(abs(quadrature.map2salm(g,s,8)-a)))
        R=quaternion.from_spherical_coords(np.pi*5/16,2*np.pi*7/17)
        y=sf.SWSH(R,s,sf.LM_range(0,8))
        max_synth=max(max_synth,np.max(abs(g[:,5,7]-a@y)))
    if max(max_rt,max_synth)>1e-12:
        raise ValueError("SWSH transform verification failed")
    return max_rt,max_synth


def transform_one(lev,radius,anchor,padding,charge_ell,grid_size):
    key=f"Lev{lev}_{radius}"
    native=np.load(OUT/f"0305_{key}.npz")
    tp=float(native["t_peak"])
    md=json.loads((RAW/"0305v2"/f"Lev{lev}"/"metadata.json").read_bytes())
    directory=RAW/"0305cce"/"GW150914"/f"Lev{lev}"/"bondi_cce"
    # Center all retarded times at the native peak before a boost. Keep this
    # origin through both the fitted transformation and the waveform transform.
    late=np.arange(anchor-padding,anchor+padding+0.01,2.)
    abd=scri.AsymptoticBondiData(time=late, ell_max=charge_ell, multiplication_truncator=max)
    for name,(_,factor) in FIELDS.items():
        t,a,file=read_modes(directory,name,md,tp,lev,radius)
        at_late = CubicSpline(t-tp,a[:,: (charge_ell+1)**2],axis=0)(late)
        if name=="h":
            full_t, full_h, hfile=t-tp, a, file
            abd.sigma[:]=factor*at_late
            abd.sigma=abd.sigma.bar
        else:
            getattr(abd,name)[:]=factor*at_late
    p = abd.bondi_four_momentum()
    print(key,"starting charge solver",len(late),np.mean(p,axis=0),flush=True)
    transformed,bms,errors=abd.map_to_superrest_frame(t_0=anchor,padding_time=padding-10,
         ell_max=charge_ell,alpha_ell_max=charge_ell,
         N_itr_maxes={"superrest":2,"CoM_transformation":4,"rotation":4,"supertranslation":4},
         rel_err_tols={"CoM_transformation":1e-8,"rotation":1e-8,"supertranslation":1e-8})
    print(key,"charge residuals",errors,"boost",bms.boost_velocity,flush=True)
    # High-resolution h, sampled at 0.1 M by a common cubic spline before applying the BMS transform.
    times=np.arange(-52.,277.0001,.1)
    strain=scri.WaveformModes(t=times,data=CubicSpline(full_t,full_h,axis=0)(times)[:,4:],
        ell_min=2,ell_max=8,dataType=scri.h,frameType=scri.Inertial,m_is_scaled_out=True,r_is_scaled_out=True)
    params=dict(supertranslation=bms.supertranslation, frame_rotation=bms.frame_rotation.components,
                boost_velocity=bms.boost_velocity, n_theta=grid_size, n_phi=grid_size)
    # Project all requested modes using the independently checked batched SWSH quadrature.
    grid=strain.to_grid(**params)
    modes=quadrature.map2salm(grid.data.reshape(-1,grid.n_theta,grid.n_phi),-2,8)
    ht={l:modes[:,l*(l+1)+2] for l in (2,3,4)}
    tag=key+"_SR"
    if (anchor,padding,charge_ell)!=(200,45,8):
        tag+=f"{anchor}P{padding}L{charge_ell}"
    if grid_size!=49:
        tag+=f"_G{grid_size}_validation"
    row=save_variant(tag,grid.t+tp,ht,float(native["mf"]),float(native["chi"]),hfile,None,
                     f"scri remnant superrest charge frame at native peak+{anchor} M")
    # Independent late shear and remnant linear momentum residuals diagnose frame quality.
    interval=(transformed.t>anchor-25)&(transformed.t<anchor+25)
    mapped_momentum=transformed.bondi_four_momentum()[interval]
    record=dict(anchor_M=anchor,padding_M=padding,ell_charge=charge_ell,
       charge_grid_step_M=2.,wave_data_grid_step_M=.1,projection_grid=grid_size,
       frame_rotation=bms.frame_rotation.components.tolist(),boost_velocity=bms.boost_velocity.tolist(),
       supertranslation_re=bms.supertranslation.real.tolist(),supertranslation_im=bms.supertranslation.imag.tolist(),
       charge_solver_errors=np.array(errors).tolist(),
       initial_bondi_momentum=np.mean(p,axis=0).tolist(),
       transformed_bondi_momentum=np.mean(mapped_momentum,axis=0).tolist(),
       mapped_late_h22_rms=float(np.sqrt(np.mean(abs(modes[(grid.t>anchor-25)&(grid.t<anchor+25),8])**2)) /
                                 float(native['mf'])),
       swsh_roundtrip_max_abs_error=angles_test()[0],swsh_independent_synthesis_max_abs_error=angles_test()[1])
    (OUT/f"0305_{tag}_bms.json").write_text(json.dumps(record,indent=2),encoding='utf-8')
    with (OUT/f"0305_{tag}_variant.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(row));wr.writeheader();wr.writerow(row)
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--lev",type=int,default=6);p.add_argument("--radius",default="R0267")
    p.add_argument("--anchor",type=int,default=200);p.add_argument("--padding",type=int,default=45)
    p.add_argument("--grid-size",type=int,default=49)
    p.add_argument("--charge-ell",type=int,default=8)
    args=p.parse_args()
    with threadpool_limits(limits=1):
        transform_one(args.lev,args.radius,args.anchor,args.padding,args.charge_ell,args.grid_size)

