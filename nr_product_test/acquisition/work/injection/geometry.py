"""Identifiable waveform power, split and regular conditioning, and controls.

Finite-window quadrature uses dimensionless remnant time and a 0.1 M_initial
sampling grid. All constrained/unconstrained columns are complex. No detector PSD.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
from pathlib import Path

import numpy as np
from scipy.linalg import qr

from spectrum import DATA, R4, REFERENCE_SPIN, modes


def write_table(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def fields(name, z):
    return {name+'_re': float(np.real(z)), name+'_im': float(np.imag(z))}


def unit_condition(x):
    return np.linalg.cond(x/np.linalg.norm(x, axis=0))


class Window:
    def __init__(self, frequencies, mass, t0, stop=80., dt=.1):
        self.omega = np.asarray(frequencies)
        self.t = t0+np.arange(round((stop-t0)/dt)+1)*dt
        self.tau = (self.t-t0)/mass
        self.weight = np.full(len(self.t), dt/mass)
        self.weight[[0,-1]] *= .5
        self.rootw = np.sqrt(self.weight)
        self.u = np.exp(-1j*np.outer(self.tau,self.omega))
        self.drive = 2*self.omega[0]-self.omega[0].conjugate()
        self.D = 1j*(self.drive-self.omega[1])
        self.r = -self.u[:,1]*np.expm1(-self.D*self.tau)/self.D
        self.r0 = self.tau*self.u[:,0]
        self.v = np.exp(-1j*self.drive*self.tau)


class Geometry:
    """Partial out free columns. Dual maps an unweighted waveform to complex K1."""

    def __init__(self, win, n, model):
        self.win = win
        u = win.u[:,:n+1]
        x = u if model=='c' else np.column_stack((u, win.r0))
        self.weighted_x = x*win.rootw[:,None]
        q, _ = qr(self.weighted_x, mode='economic')
        self.q = q
        r = win.r*win.rootw
        self.r_perp = r-q@(q.conj().T@r)
        self.norm = np.linalg.norm(self.r_perp)
        self.fraction = self.norm/np.linalg.norm(r)
        self.dual = self.r_perp.conj()*win.rootw/self.norm**2
        self.weighted_full = np.column_stack((self.weighted_x, r))
        self.weighted_split = np.column_stack((self.weighted_x,win.v*win.rootw))
        # Independent direct SVD coefficients for the matched and noise-free controls.
        self.scales = np.linalg.norm(self.weighted_full, axis=0)
        self.pinv = np.linalg.pinv(self.weighted_full/self.scales)/self.scales[:,None]

    def fit(self, h):
        return self.pinv@(h*self.win.rootw)

    def shape_metrics(self, n, model, predicted):
        w = self.win
        lambdas = list(1j*w.omega[:n+1])
        if model=='d':
            # A repeated exponent includes the derivative tau*u0.
            lambdas.append(1j*w.omega[0])
        lc = 1j*w.drive
        para = np.prod([abs((lc-l)/(lc+np.conj(l))) for l in lambdas])
        # Continuous half-line complex Cauchy Gram determinant ratio: ||Qv||.
        infinite = para/np.sqrt(2*lc.real)/abs(w.D)
        plus_const_shift = self.dual @ (w.tau*w.u[:,1])
        return dict(norm_R_perp=self.norm,norm_fraction_R=self.fraction,
                    frac_power_R=self.fraction**2,pred_visible_l2=abs(predicted)*self.norm,
                    pred_visible_rms=abs(predicted)*self.norm/np.sqrt(w.tau[-1]),
                    halfline_norm_R_perp=infinite,
                    cond_regular_unit=unit_condition(self.weighted_full),
                    cond_split_unit=unit_condition(self.weighted_split),
                    cond_regular_native=np.linalg.cond(self.weighted_full),
                    cond_split_native=np.linalg.cond(self.weighted_split),
                    cond_pair_regular=unit_condition(np.stack((w.u[:,1],w.r),axis=1)*w.rootw[:,None]),
                    cond_pair_split=unit_condition(np.stack((w.u[:,1],w.v),axis=1)*w.rootw[:,None]),
                    **fields('response_to_tau_u1',plus_const_shift))


def calibration():
    with (R4/'data'/'nr_parent_0305.csv').open(newline='') as f:
        row = next(csv.DictReader(f))
    a = complex(float(row['A0_re']),float(row['A0_im']))
    b = complex(float(row['A1_re']),float(row['A1_im']))
    with (R4/'data'/'ky_fig3_table1_check.csv').open(newline='') as f:
        zrow = next(x for x in csv.DictReader(f) if x['channel']=='00c0')
    z = complex(float(zrow['tab_re']),float(zrow['tab_im']))
    return a,b,z,float(row['mf_over_m'])


def main():
    a,b,z,mass = calibration()
    om = modes(REFERENCE_SPIN)
    rows = []
    for t0 in range(21):
        w = Window(om,mass,t0)
        predicted = -w.D*z*abs(a)**2*a*np.exp(-1j*w.drive*(t0-3)/mass)
        for n in range(3,8):
            for model in ('c','d'):
                geo = Geometry(w,n,model)
                rows.append(dict(t0_M=t0,t_end_M=w.t[-1],dt_M=.1,mf=mass,chi=REFERENCE_SPIN,
                                 N=n,model=model,**fields('K_pred_KY_phase',predicted),
                                 **geo.shape_metrics(n,model,predicted)))
    write_table(DATA/'injection_geometry_0305.csv',rows)
    for r in rows:
        if r['t0_M']==3:
            print(r['N'],r['model'], *(round(r[k],8) for k in ('norm_R_perp','norm_fraction_R','pred_visible_rms','cond_regular_unit','cond_split_unit')))


if __name__=='__main__':
    main()
