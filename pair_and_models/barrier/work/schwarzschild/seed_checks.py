"""Localized and mixed real Schwarzschild seeds, retained through cubic order."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import numpy as np

from barrier import Barrier, GAUNT, coords, coupling
from observer_fits import (CENTRAL, DEFAULT, OBSERVER, SAMPLE, WIDTH, divided,
                           linfit, matrix, one_fit, predict, save_csv)


MIXED_B = 0.08 - 0.04j
DX = (0.04, 0.02, 0.01)
TMAX = 33.


def seed_amplitudes(b):
    s = np.array([m.s for m in b.modes])
    ends = np.array([m.shape(np.array([1., 0.])) for m in b.modes])
    value_and_velocity = np.column_stack((ends, s[:,None]*ends))
    mat = np.column_stack([component for row in value_and_velocity[1:]
                           for component in (2*row.real, -2*row.imag)])
    solved = np.linalg.solve(mat, -value_and_velocity[0].real)
    localized = np.array([0.5, complex(*solved[:2]), complex(*solved[2:])])
    print("localized A; endpoint condition; displacement/velocity residuals",
          localized, np.linalg.cond(mat), 2*(localized@value_and_velocity).real)
    return np.array([localized, [0.5,MIXED_B,0.]])


def source_fields(psi, lx, dtau=False):
    """Real F or its time derivative from all positive and mirror modes."""
    if dtau:
        u, v, ux, vv, uxv = psi.transpose(1,0,2)
        return GAUNT*np.stack((3*lx*u*u*v, v*v*ux+u*vv*ux+u*v*uxv), axis=1)
    u, v, ux = psi.transpose(1,0,2)
    return GAUNT*np.stack((lx*u*u*u, u*v*ux), axis=1)


def evolve(b, amplitudes, dx):
    dt = dx/2
    halfgrid = round(np.ceil((TMAX+max(abs(x) for x in OBSERVER)+4)/dx))
    x = np.arange(-halfgrid,halfgrid+1)*dx
    z, rho, height = coords(x)
    p, hx = z*z*rho, 1-2*z*z
    pot = p*(6+z)
    lx = coupling(x)
    s = np.array([m.s for m in b.modes])
    q = np.array([m.shape(z) for m in b.modes])
    q_t = s[:,None]*q
    q_x = -p*np.array([m.deriv(z) for m in b.modes])-hx*q_t
    profiles = np.stack((q,q_t,q_x),axis=1)

    def combine(a, prof):
        return 2*np.einsum("ak,kfn->afn",a,prof,optimize=False).real

    f0 = source_fields(combine(amplitudes, profiles), lx)
    q_t2 = s[:,None]*q_t
    q_xt = s[:,None]*q_x
    f1 = source_fields(combine(amplitudes,np.stack((q,q_t,q_x,q_t2,q_xt),axis=1)),
                       lx,dtau=True)
    profiles *= np.exp(-s[:,None,None]*height)
    basis = np.ascontiguousarray(np.concatenate((profiles.real,-profiles.imag))
                                 .reshape(2*len(s),-1))
    now = np.zeros((len(amplitudes),2,len(x)))
    previous = np.zeros_like(now)
    steps = round(TMAX/dt)
    stride = round(SAMPLE/dt)
    observers = [halfgrid+round(v/dx) for v in OBSERVER]
    history = np.empty((steps//stride+1,len(amplitudes),2,len(observers)))
    for j in range(steps+1):
        if j % stride == 0:
            history[j//stride] = now[:,:,observers]
        if j==steps:
            break
        t = j*dt
        w = t-height
        later = 2*now-previous
        later[:,:,2:-2] += (
            (-now[:,:,4:]+16*now[:,:,3:-1]-30*now[:,:,2:-2]+16*now[:,:,1:-3]-now[:,:,:-4])
            *(dt/dx)**2/12 - dt*dt*pot[2:-2]*now[:,:,2:-2])
        # Fully active cells use the centered source. In newly active cells
        # integrate the local constant and linear source against the leapfrog tent.
        phase = amplitudes*np.exp(s*t)
        factors = 2*np.concatenate((phase.real,phase.imag),axis=1)
        profiles_t = (factors@basis).reshape(len(amplitudes),3,len(x))
        src = source_fields(profiles_t,lx)
        later += dt*dt*src*(w>=dt)
        edge = (w > -dt) & (w < dt)
        if edge.any():
            we = w[edge]
            area = ((we+dt)**2-2*np.maximum(we,0)**2)/2
            first = ((we+dt)**3-2*np.maximum(we,0)**3)/6
            later[:,:,edge] += f0[:,:,edge]*area+f1[:,:,edge]*first
        previous,now = now,later
    return np.arange(len(history))*SAMPLE, history


def weak_shift(tau, modes, cubic, b_obs, fundamental, channel, predicted_n, a, start):
    sn = [m.s for m in modes]
    s0,s1,_ = sn
    sigma = 2*s0+s0.conjugate()
    # Divide the physical field by a and remove the known linear fundamental.
    # The remaining seed is a genuine free first overtone.
    seed = 2*(b_obs*np.exp(s1*tau)).real
    total = fundamental+seed+a*a*cubic
    result, used, curves = one_fit(tau,total-fundamental,sn,channel,"full_real",
                                   start,DEFAULT,True)
    u = tau[used]-start
    base,_ = matrix(u,sn,sigma,channel,DEFAULT,start,"full_real","fixed")
    # First-order variable-projection prediction over exactly the same window.
    # Only the two new columns differentiate the linear overtone frequency.
    deriv = b_obs*np.exp(s1*start)*u*np.exp(s1*u)
    jac = np.column_stack((base,2*deriv.real,-2*deriv.imag))
    def predict_shift(signal):
        c,_,_ = linfit(jac,signal)
        return 1j*complex(*c[-2:])
    slope_full = predict_shift(a*a*cubic[used])
    slope_pole = predict_shift(2*(a*a*predicted_n*divided(tau[used],s1,sigma)).real)
    return (result, slope_full, slope_pole, 1j*a*a*predicted_n/b_obs,
            1j*a*a*predicted_n*np.exp((sigma-s1)*start)/b_obs, used, curves)


def mixed_tone_check(tau, y, sn, channel, used, start):
    s0,s1,_=sn
    sigma=2*s0+s0.conjugate()
    u=tau[used]-start
    base,nt=matrix(u,sn,sigma,channel,DEFAULT,start,"full_real","resonant")
    # One overtone and two fundamental factors (including mirrors).
    leading=(2*s0+s1, s0+s0.conjugate()+s1, 2*s0+s1.conjugate())
    tones=[np.exp(q*u) for q in leading]
    mat=np.column_stack([base]+[g for e in tones for g in (2*e.real,-2*e.imag)])
    norms=np.linalg.norm(mat,axis=0)
    c,_,rank,sv=np.linalg.lstsq(mat/norms,y[used],rcond=None)
    c /=norms
    n=complex(c[2*(nt-1)],c[2*(nt-1)+1])*np.exp(-sigma*start)
    return n,sv[0]/sv[-1],rank,mat.shape[1],mat@c


def main():
    b=Barrier(52)
    amplitudes = seed_amplitudes(b)
    # Vary only the auxiliary amplitudes while keeping the fundamental fixed.
    # Each forced field is a cubic polynomial in this real scaling parameter.
    grouped = []
    for alpha in (1.,-1.,0.5,-0.5):
        varied = amplitudes.copy()
        varied[:,1:] *= alpha
        grouped.extend(varied)
    sn = [m.s for m in b.modes]
    s0, s1, _ = sn
    predicted = predict(b)
    obs_z,_,height = coords(np.array(OBSERVER))
    q = np.array([m.shape(obs_z) for m in b.modes])
    runs = {}
    isolated = {}
    for dx in DX:
        t, all_runs = evolve(b,np.array(grouped),dx)
        runs[dx] = all_runs[:,:2]
        isolated[dx] = (2/3)*(all_runs[:,4:6]+all_runs[:,6:8])-(1/6)*(all_runs[:,:2]+all_runs[:,2:4])
    fits, waves = [], []
    for side,x in enumerate(OBSERVER):
        tau=t-height[side]
        for k, seed in enumerate(("localized","mixed")):
            pieces=2*np.real((amplitudes[k]*q[:,side])[:,None]
                             *np.exp(np.asarray(sn)[:,None]*tau[None,:]))
            lin=pieces.sum(axis=0)
            values={}
            for ci,channel in enumerate(("odd","derivative")):
                finest = runs[DX[-1]][:,k,ci,side]
                values[channel] = finest
                values[channel+"_isolated"] = isolated[DX[-1]][:,k,ci,side]
                for dx in DX:
                    cubic = runs[dx][:,k,ci,side]
                    for start in (5.,6.,7.,8.):
                        fit,used,primary_curves=one_fit(tau,cubic,sn,channel,"full_real",start,DEFAULT,False)
                        extra_n,extra_cond,rank,ncol,extra_curve=mixed_tone_check(
                            tau,cubic,sn,channel,used,start)
                        if dx==DX[-1] and start==CENTRAL:
                            for key,vals in (("primary",primary_curves["resonant"]),
                                             ("leading_mixed_tones",extra_curve)):
                                v=np.full(len(t),np.nan)
                                v[used]=vals
                                values[channel+"_fit_"+key]=v
                        tag_fit,_,_=one_fit(tau,isolated[dx][:,k,ci,side],sn,channel,
                                            "full_real",start,DEFAULT,False)
                        tag_n=complex(tag_fit["N_re"],tag_fit["N_im"])
                        n=complex(fit["N_re"],fit["N_im"])
                        pred=predicted[channel][side]
                        rows = (0.05,0.10) if seed=="mixed" and dx==DX[-1] else (None,)
                        window_diff = np.max(abs((cubic-finest)[used]))
                        denom = np.max(abs(finest[used]))
                        for a in rows:
                            row=dict(seed=seed,dx=dx,x=x,channel=channel,start=start,stop=start+WIDTH,
                                     a="" if a is None else a,
                                     N_fit_re=n.real,N_fit_im=n.imag,N_pred_re=pred.real,N_pred_im=pred.imag,
                                     N_relative_error=abs(n/pred-1),condition=fit["condition_stable"],
                                     cycled_N_re=tag_n.real,cycled_N_im=tag_n.imag,
                                     cycled_N_relative_error=abs(tag_n/pred-1),
                                     mixed_tones_N_re=extra_n.real,mixed_tones_N_im=extra_n.imag,
                                     mixed_tones_N_relative_error=abs(extra_n/pred-1),
                                     mixed_tones_condition=extra_cond,mixed_tones_rank=rank,
                                     mixed_tones_columns=ncol,
                                     rel_rms_fixed=fit["rel_rms_fixed"],rel_rms_stable=fit["rel_rms_stable"],
                                     waveform_max_error_vs_finest=window_diff,
                                     waveform_relative_error_vs_finest=window_diff/denom)
                            for name in ("delta_omega", "linearized_full", "linearized_N_only",
                                         "iN_over_B_at_switch","iN_over_B_at_window"):
                                row[name+"_re"]=""
                                row[name+"_im"]=""
                            row.update(weak_rel_rms_fixed="",weak_rel_rms_free="",free_at_bound="")
                            if a is not None:
                                b_obs=amplitudes[k,1]*q[1,side]
                                z,sl1,sl2,loc0,locwin,selected,m=weak_shift(
                                    tau,b.modes,cubic,b_obs,pieces[0],channel,pred,a,start)
                                for name,val in (("delta_omega",complex(z["shift_re"],z["shift_im"])),
                                                 ("linearized_full",sl1),("linearized_N_only",sl2),
                                                 ("iN_over_B_at_switch",loc0),("iN_over_B_at_window",locwin)):
                                    row[name+"_re"] = val.real
                                    row[name+"_im"] = val.imag
                                row.update(weak_rel_rms_fixed=z["rel_rms_fixed"],
                                           weak_rel_rms_free=z["rel_rms_free"],free_at_bound=z["free_at_bound"])
                                if start==CENTRAL and a==0.10:
                                    for name in ("fixed","free"):
                                        v=np.full(len(t),np.nan)
                                        v[selected]=a*(m[name]+pieces[0,selected])
                                        values[channel+"_weak_"+name] = v
                            fits.append(row)
            for j in np.flatnonzero(tau>=0):
                row=dict(seed=seed,x=x,t=t[j],tau=tau[j],psi1=lin[j],psi1_n0=pieces[0,j],
                         psi1_n1=pieces[1,j],psi1_n2=pieces[2,j])
                for ch in ("odd","derivative"):
                    row["psi3_"+ch]=values[ch][j]
                    row["psi3_"+ch+"_cycled"]=values[ch+"_isolated"][j]
                    for kind in ("primary","leading_mixed_tones"):
                        v=values[ch+"_fit_"+kind][j]
                        row["psi3_"+ch+"_fit_"+kind]="" if np.isnan(v) else v
                    row["psi_a0p1_"+ch] = 0.1*lin[j]+0.001*values[ch][j]
                    for name in ("fixed","free"):
                        key=ch+"_weak_"+name
                        v=values.get(key)
                        row[key]="" if v is None or np.isnan(v[j]) else v[j]
                waves.append(row)
    save_csv("schw_seeds_waveforms.csv",waves)
    save_csv("schw_seeds_fits.csv",fits)
    print("waveform rows",len(waves),"fit rows",len(fits))


if __name__=="__main__":
    main()
