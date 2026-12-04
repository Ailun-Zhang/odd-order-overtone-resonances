"""Schwarzschild scalar QNMs, retarded null waveforms and resolved close-pair fits."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from pathlib import Path
import csv
import numpy as np
from numpy.polynomial.chebyshev import chebval
from scipy import optimize
from barrier import Barrier, GAUNT, continued_fraction, coords, divided_odd, harmonics, to_cheb
from evolution import evolve_scri, frequency_response


DATA = Path(__file__).resolve().parents[2]/'data'
SITES = ('horizon','x_m8','x_p8','infinity')
FINITE = coords(np.array([-8.,8.]))[0]


def emit(name, rows):
    def unpack(row):
        result = {}
        for key, value in row.items():
            if isinstance(value, (complex, np.complexfloating)):
                result[key+'_re'], result[key+'_im'] = value.real,value.imag
            else:
                result[key] = value
        return result
    rows = [unpack(row) for row in rows]
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (DATA/f'schw_{name}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def at_sites(b, kind, freq, raw):
    field, _ = frequency_response(b,kind,freq,raw)
    if kind == 'odd':
        return np.r_[field[0], chebval(2*FINITE-1,to_cheb(field)), field[-1]]
    return field(FINITE)


def contour(b, kind, raw, radius=0.02):
    s1 = b.modes[1].s
    offsets = radius*np.exp(2j*np.pi*np.arange(12)/12)
    vals = np.array([at_sites(b,kind,s1+step,raw) for step in offsets])
    return np.mean(vals*offsets[:,None],axis=0),np.mean(vals,axis=0)


def divdiff(s1, sdrive, t):
    diff = sdrive-s1
    if abs(diff)<1e-14:
        return t*np.exp(s1*t)
    return np.exp(s1*t)*np.expm1(diff*t)/diff


def complex_fit(columns, signal):
    mat = np.array(columns).T
    scale = np.linalg.norm(mat,axis=0)
    normed = mat/scale
    coeff, _, _, sv = np.linalg.lstsq(normed,signal,rcond=None)
    coeff /= scale
    return coeff, np.linalg.norm(signal-mat@coeff)/np.linalg.norm(signal), sv[0]/sv[-1]


def real_fit(columns, signal):
    arr = np.array(columns).T
    mat = np.column_stack([2*arr.real,-2*arr.imag])
    scale = np.linalg.norm(mat,axis=0)
    coeff, _, _, sv = np.linalg.lstsq(mat/scale,signal,rcond=None)
    coeff /= scale
    fitted = mat@coeff
    k = arr.shape[1]
    return coeff[:k]+1j*coeff[k:], np.linalg.norm(signal-fitted)/np.linalg.norm(signal), sv[0]/sv[-1], fitted


def measure_pair(t,s1,sd,base,nval,delta):
    # Isolated positive-frequency pair; its smoothly varying coefficients follow
    # from the retarded pole plus drive residues. Both amplitudes refer to tau=0.
    tone = np.exp(s1*t)
    divided = divdiff(s1,sd,t)
    pair = base*tone+nval*divided
    _, rfixed, _ = complex_fit([tone],pair)
    amp,err,kstable=complex_fit([tone,divided],pair)
    split = {}
    if delta>0:
        ac,es,ks = complex_fit([tone,np.exp(sd*t)],pair)
        split = dict(split_1=ac[0],split_drive=ac[1],split_cond=ks,split_residual=es)
    # Add the resolved cubic pair to a prescribed independently seeded linear overtone.
    # delta_omega is quoted in omega units, delta_omega=i*delta_s.
    seed, strength = 0.08-0.03j,0.015
    total = seed*tone + strength*pair
    def varpro(v):
        col = np.exp((s1+complex(*v))*t)
        c = np.vdot(col,total)/np.vdot(col,col)
        res = (c*col-total)/np.linalg.norm(total)
        return np.r_[res.real,res.imag]
    opt=optimize.least_squares(varpro,[0.,0.],xtol=2e-14,ftol=2e-14,gtol=1e-14)
    shift = 1j*complex(*opt.x)
    # Local logarithmic derivative at the center of leverage, and at signal turn-on.
    weights = abs(tone)**2
    mean = np.average(t,weights=weights)
    tref = np.average((t+mean)/2,weights=weights*(t-mean)**2)
    pred0=1j*strength*nval/(seed+strength*base)
    tr = strength*nval*divdiff(s1,sd,tref) + (seed+strength*base)*np.exp(s1*tref)
    local=1j*strength*nval*np.exp(sd*tref)/tr
    return dict(stable_B=amp[0],stable_N=amp[1],stable_cond=kstable,stable_residual=err,
                fixed_pair_power_fraction=1-rfixed**2,linear_B=seed,cubic_weight=strength,
                apparent_delta_omega=shift,iN_over_B_at_zero=pred0,effective_epoch=tref,
                iN_over_B_local=local,free_relative_residual=np.linalg.norm(opt.fun),**split)


def execute():
    guesses = [-.1935-.9673j,-.591-.928j,-1.017-.862j]
    cf = [continued_fraction(g,300) for g in guesses]
    spectra, particular_rows, scans = [], [], []
    for deg in [28,40,52,64]:
        bl = Barrier(deg)
        for n,mode in enumerate(bl.modes):
            spectra.append(dict(degree=deg,n=n,omega_spectral=1j*mode.s,omega_cf=1j*cf[n],
                cf_depth300_vs150=abs(cf[n]-continued_fraction(guesses[n],150)),
                spectral_minus_cf_abs=abs(mode.s-cf[n])))
        s0,s1 = [m.s for m in bl.modes[:2]]
        sd = 2*s0+s0.conjugate()
        g = harmonics(bl.modes[0],bl.z,bl.p,bl.hx)
        for idx,kind in enumerate(['odd','derivative']):
            sites = SITES if idx==0 else SITES[1:3]
            obs = at_sites(bl,kind,sd,g[idx][0])
            res,_ = contour(bl,kind,g[idx][0])
            for site,pp,rr in zip(sites,obs,res):
                particular_rows.append(dict(degree=deg,case=kind,site=site,drive_particular=pp,
                    pole_source_residue=rr,N_eff=(sd-s1)*pp,split_1=rr/(s1-sd),
                    B_pair=rr/(s1-sd)+pp))
    emit('spectrum',spectra)
    emit('residues',particular_rows)
    b = Barrier(52)
    s0,s1,s2 = [m.s for m in b.modes]
    sd0 = 2*s0+s0.conjugate()
    actual_d=abs(sd0-s1)/(-s1.real)
    shapes = harmonics(b.modes[0],b.z,b.p,b.hx)
    tw = np.arange(3.,10.0001,0.05)
    for ix,kind in enumerate(['odd','derivative']):
        sites = SITES if ix==0 else SITES[1:3]
        raw=shapes[ix][0]
        res, finite_part = contour(b,kind,raw)
        for target in [0.,.0003,.003,.03,actual_d,.1]:
            sd=s1+(sd0-s1)*target/actual_d
            if target==0:
                base, nn = finite_part, res
            else:
                pp = at_sites(b,kind,sd,raw)
                base,nn = res/(s1-sd)+pp,(sd-s1)*pp
            for site,bb,coeff in zip(sites,base,nn):
                scans.append(dict(case=kind,site=site,d=target,
                    physical_drive=int(target==actual_d),omega_drive=1j*sd,window_lo=3.,window_hi=10.,
                    **measure_pair(tw,s1,sd,bb,coeff,target)))
    emit('pair_scan',scans)

    # A full time-domain evolution on the compact interval for the b interaction.
    times = np.arange(0.,22.0001,.04)
    state = evolve_scri(b,times,return_state=True)
    low=evolve_scri(Barrier(40),times)
    n=len(b.z)
    state_wave = 2*state[:n].sum(axis=1).real
    projection=b.modes[1].left@state[:,0,:]
    force = GAUNT*shapes[0][0]*divided_odd(b.z)
    pred=np.dot(b.modes[1].left[n:],force/b.mass)
    ka=divdiff(s1,sd0,times)
    # A controlled source-frequency sweep at fixed geometry. Only sd0 arises from
    # cubing the physical linear mode. Projection is applied to the evolved state.
    projection_rows=[]
    for dtest in [0.,.0003,.003,.03,actual_d,.1]:
        sd=s1+(sd0-s1)*dtest/actual_d
        if dtest==actual_d:
            series=projection
        else:
            shifted=evolve_scri(b,times,offset=sd-sd0,return_state=True)
            series=b.modes[1].left@shifted[:,0,:]
        window=(times>=3)&(times<=10)
        tt=times[window]
        first=np.exp(s1*tt)
        pars,err,k=complex_fit([first,divdiff(s1,sd,tt)],series[window])
        item=dict(d=dtest,physical_drive=int(dtest==actual_d),site='infinity',
                  N_projected=pars[1],N_expected=pred,B_projected=pars[0],
                  stable_cond=k,relative_residual=err,
                  fixed_overtone_power=1-complex_fit([first],series[window])[1]**2)
        if dtest:
            pc,err,k=complex_fit([first,np.exp(sd*tt)],series[window])
            item.update(split_1=pc[0],split_drive=pc[1],split_cond=k,split_residual=err)
        projection_rows.append(item)
    emit('projected_evolutions',projection_rows)
    fitrows,curves=[],[]
    for site,ip,jp in [('horizon',0,0),('infinity',n-1,-1)]:
        raw=state_wave[ip]
        truth = next(v['N_eff'] for v in particular_rows if v['degree']==52
                     and v['case']=='odd' and v['site']==site)
        models={}
        for lo,hi in [(3.,13.),(4.,14.),(5.,15.),(5.,19.),(6.,20.),(7.,21.),(8.,22.)]:
            mask=(times>=lo)&(times<=hi)
            t=times[mask]
            plain=[np.exp(s*t) for s in (s0,s1,3*s0,s2)]
            for tail_terms in [0,2,4]:
                cols=plain+[divdiff(s1,sd0,t)]
                # Each complex placeholder supplies two independent real inverse powers.
                power=4 if site=='infinity' else 7
                for j in range(0,tail_terms,2):
                    cols.append((1+t/6)**(-power-j)+1j*(1+t/6)**(-power-j-1))
                cc,err,cond,with_pair=real_fit(cols,raw[mask])
                cols_without=[col for i,col in enumerate(cols) if i!=4]
                _,r_no,k_no,no_refit=real_fit(cols_without,raw[mask])
                fitrows.append(dict(site=site,lo=lo,hi=hi,tail_terms=tail_terms,N_fit=cc[4],
                    N_reference=truth,relative_N_error=abs(cc[4]-truth)/abs(truth),
                    with_residual=err,without_residual=r_no,with_cond=cond,without_cond=k_no))
                if (lo,hi,tail_terms)==(6.,20.,4):
                    models['with'],models['without']=with_pair,no_refit
                    curve_mask=mask
        count=0
        for i,t in enumerate(times):
            row=dict(site=site,tau=t,psi3=raw[i],psi3_degree40=2*low[jp,:,i].sum().real,
                drive_harmonic=state[ip,0,i],third_harmonic=state[ip,1,i],
                projected_drive=b.modes[1].vec[ip]*projection[i],
                projected_model=b.modes[1].vec[ip]*pred*ka[i])
            if curve_mask[i]:
                row.update(fit_with_pair=models['with'][count],fit_without_divided=models['without'][count])
                count+=1
            curves.append(row)
    emit('scri_waveforms',curves)
    emit('scri_fits',fitrows)
    print('Schwarzschild d',actual_d,'projected waveform rel. L2',
          np.linalg.norm(projection-pred*ka)/np.linalg.norm(projection))
    print('Resolution max|degree 52-40|',np.max(abs(state_wave[[0,-1]]-2*low[[0,-1]].sum(axis=1).real)))


if __name__=='__main__':
    execute()
