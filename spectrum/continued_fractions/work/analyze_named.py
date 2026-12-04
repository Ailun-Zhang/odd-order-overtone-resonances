"""Form complex detunings before fitting. Preserve small numbers using scaled nu."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path

import numpy as np

from near_extremal import DATA, angular_value, matched_nu


CHANNELS = [(0, 0, 0, 1), (0, 1, 0, 2), (0, 1, 1, 3)]
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8"))


def write(name, cols, rows):
    with (DATA/name).open("w", newline="") as dest:
        w = csv.writer(dest)
        w.writerow(cols.split())
        w.writerows(rows)


def mismatch(values, indices):
    a, b, c, t = indices
    return (values[a]-values[t]) + (values[b]-values[c].conj())


def power_fit(eps, dif):
    p, log_amp = np.polyfit(np.log(eps), np.log(np.abs(dif)), 1)
    cs = dif/eps**p
    return (p, np.exp(log_amp), cs.mean(), np.std(cs)/abs(cs.mean()))


def deep_channels():
    deep = read(DATA/"deep_22.csv")
    d = np.sqrt(7-2.25-angular_value(2, 2, 1).real)
    kvals = np.array([matched_nu(1., 2, d, n)[1] for n in range(4)])
    rows, summary = [], []
    for ch in CHANNELS:
        a,b,c,t = ch
        u = (kvals[a]+kvals[b]-kvals[t])/2
        v = -np.conj(kvals[c])/2
        lower = abs(abs(u)-abs(v))
        upper = abs(u)+abs(v)
        sub = []
        for e in sorted(set(deep["eps"]), reverse=True):
            group = np.sort(deep[deep["eps"]==e], order="n")
            nums = group["nu_re"]+1j*group["nu_im"]
            match = group["match_nu_re"]+1j*group["match_nu_im"]
            delta = e*mismatch(nums,ch)/2
            dm = e*mismatch(match,ch)/2
            lead = e*(u*e**(-2j*d)+v*e**(2j*d))
            rows.append((t,e,delta.real,delta.imag,abs(delta),abs(2*delta/(e*nums[t].imag)),
                         dm.real,dm.imag,lead.real,lead.imag))
            if e <= 1e-4:
                sub.append((e,delta))
        eps = np.array([x[0] for x in sub])
        dif = np.array([x[1] for x in sub])
        p, amp, _, _ = power_fit(eps,dif)
        summary.append((t,u.real,u.imag,v.real,v.imag,lower,upper,p,amp))
    write("deep_named_detunings.csv",
        "target_n eps Re_Delta Im_Delta abs_Delta q Re_matched Im_matched Re_first_order Im_first_order", rows)
    write("matching_coefficients.csv",
        "target_n Re_U Im_U Re_V Im_V lower_first_order upper_first_order p_deep_fit abs_C_deep_fit", summary)
    period=[]
    for phase in np.linspace(0.,2*np.pi,257):
        # Only the phase matters in the reduced equation. No finite-spin
        # Teukolsky frequency is assigned to these unit-circle test points.
        representative=np.exp(-phase/(2*d))
        exact=np.array([matched_nu(representative,2,d,n)[0] for n in range(4)])
        for ch in CHANNELS:
            a,b,c,t=ch
            z=np.exp(1j*phase)
            approx=((kvals[a]+kvals[b]-kvals[t])*z-(kvals[c]*z).conj())/2
            v=mismatch(exact,ch)/2
            period.append((phase,t,v.real,v.imag,abs(v),abs(v-approx)))
    write("matching_period.csv",
          "phase target_n Re_Delta_over_eps Im_Delta_over_eps abs_Delta_over_eps linearization_error",
          period)


def main_channels():
    arr = [read(DATA/f"qnm_22{n}.csv") for n in range(4)]
    freq = np.stack([r["Re"]+1j*r["Im"] for r in arr])
    grid = arr[0]
    eps,chi = grid["eps"],grid["chi"]
    rows, fitrows, indiv = [], [], []
    for n in range(4):
        v = 2*(freq[n]-1.)/eps
        for cap in (.016,.035,.06):
            k = eps<=cap
            coeff = np.polynomial.polynomial.polyfit(eps[k], v[k], 2)
            delta_est = -coeff[0]-1j*(n+.5)
            indiv.append([n,cap,int(k.sum()),delta_est.real,delta_est.imag,
                          coeff[1].real/2,coeff[1].imag/2])
    for ch in CHANNELS:
        t = ch[-1]
        dif = mismatch(freq,ch)
        qual = abs(dif)/abs(freq[t].imag)
        for vals in zip(chi,eps,dif,qual):
            a,e,val,q = vals
            rows.append([a,e,t,val.real,val.imag,abs(val),q])
        for cap in (.016,.035,.06):
            mask = eps<=cap
            p,amp,c,scatter = power_fit(eps[mask],dif[mask])
            pairs = [r for r in indiv if r[1]==cap]
            c2s = np.array([r[-2]+1j*r[-1] for r in pairs])
            coeff = mismatch(c2s,ch)
            fitrows.append([t, eps[mask].min(),cap,int(mask.sum()),p,amp,c.real,c.imag,
                            scatter,coeff.real,coeff.imag])
    write("named_detunings.csv", "chi eps target_n Re_Delta Im_Delta abs_Delta q", rows)
    write("named_grid_fits.csv", "target_n eps_min eps_max N p abs_C_log Re_C_mean Im_C_mean relative_complex_scatter Re_c2_delta Im_c2_delta",fitrows)
    write("individual_22_fits.csv", "n eps_max N delta_fit_re delta_fit_im c2_re c2_im", indiv)


if __name__ == "__main__":
    deep_channels()
    if (DATA/"qnm_223.csv").exists():
        main_channels()
