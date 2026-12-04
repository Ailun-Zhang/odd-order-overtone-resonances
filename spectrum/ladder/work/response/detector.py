"""Single omitted cubic, deterministic bias and Fisher precision for a specified 22 channel.

Inputs are bounded, public NR and design-curve samples shipped in data/. Two
polarizations have the same effective spectral weight, and all inputs use the
same taper. Ratios eliminate distance, antenna scale and PSD normalization.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from projections import KY_SPIN
from ringdown import frequency


DATA = Path(__file__).resolve().parents[2] / "data"
MF = .9520
M_SUN_S = 4.9254909476412675e-6
Z_KY = .233595+.065330j
COLS = {
    "221": ["u1"],
    "221_free_freq": ["u1","tu1"],
    "220_221": ["u1","u0"],
    "220_221_free_freq": ["u1","u0","tu1"],
    "220_to_224": ["u1","u0","u2","u3","u4"],
    "220_to_224_free_freq221": ["u1","u0","u2","u3","u4","tu1"],
}


def get_qnms():
    modes = np.array([.373671684-.088962316j, .346710997-.273914875j,
                      .301053455-.478276984j, .251504962-.705148202j,
                      .207514580-.946844890j])
    for chi in [0,.1,.2,.3,.4,.48,.55,.6,.64,.67,KY_SPIN]:
        for n,z in enumerate(modes):
            modes[n] = frequency(chi,2,n,z,1400,20)
        assert np.all(np.diff(modes.imag)<0)
    return modes


def interp_weight(f, curve, low, high):
    result = np.zeros_like(f)
    ok = (f>=low)&(f<=high)&(f>=curve["f_Hz"][0])&(f<=curve["f_Hz"][-1])
    asd = np.exp(np.interp(np.log(f[ok]),np.log(curve["f_Hz"]),
                           np.log(curve["strain_ASD_per_sqrt_Hz"])))
    result[ok] = asd**-2
    return result


def lisa_weight(f):
    # Robson, Cornish & Liu (2019), Eq. (1), (10), (11), (14) and Table I
    # (four-year Galactic confusion + the analytic instrumental response).
    result = np.zeros_like(f)
    keep = (f>=1e-5)&(f<=.3)
    f = f[keep]
    length = 2.5e9
    transfer = 299792458/(2*np.pi*length)
    oms = (1.5e-11)**2*(1+(2e-3/f)**4)
    acc = (3e-15)**2*(1+(4e-4/f)**2)*(1+(f/8e-3)**4)
    instrument = 10/(3*length**2)*(oms+4*acc/(2*np.pi*f)**4)*(1+.6*(f/transfer)**2)
    # exp[-f^alpha + beta*f*sin(kappa*f)]; avoid overflow where tanh
    # already makes the Galactic contribution negligible.
    confusion = np.zeros_like(f)
    low_f = f<.02
    low = f[low_f]
    confusion[low_f] = (9e-45*low**(-7/3)*np.exp(-low**.138-221*low*np.sin(521*low))
                        *(1+np.tanh(1680*(.00113-low))))
    result[keep] = 1/(instrument+confusion)
    return result


def taper_window(t, end, width):
    if width == 0:
        return np.ones_like(t)
    margin = np.minimum.reduce([t,end-t,np.full_like(t,width)])
    return np.sin(np.pi*margin/(2*width))**2


def snr_thresholds(modes, nr, calibration, curves, step, length, taper):
    t = np.arange(round(57/step)+1)*step  # initial-mass units
    tau = t/MF
    tap = taper_window(t,57.,taper)
    omega_c = 2*modes[0]-modes[0].conjugate()
    c = abs(Z_KY)*float(calibration["A220"])**3
    b = float(calibration["A221"])
    c_over_b = Z_KY*float(calibration["A220"])**3/b * np.exp(
        -1j*float(calibration["theta221_minus_theta220_rad"]))
    nr_h = CubicSpline(nr["t_after_peak_Minitial"],
                        nr["rh22_over_Mf_re"]+1j*nr["rh22_over_Mf_im"])(t+3)
    timeseries = {"nr": nr_h, "v": np.exp(-1j*omega_c*tau)}
    for j,w in enumerate(modes):
        timeseries[f"u{j}"] = np.exp(-1j*w*tau)
    timeseries["tu1"] = tau*timeseries["u1"]
    freq_hats = np.abs(np.fft.fftfreq(length,step/MF))
    spectra = {k:np.fft.fft(v*tap,length) for k,v in timeseries.items()}
    output = []
    for config,mass in [("white",68),("O5_HLV",68),("ET_D",68),("CE40",68),("LISA",1e6)]:
        f = freq_hats/(mass*M_SUN_S)
        if config == "white":
            weight = np.ones_like(f)
        elif config == "LISA":
            weight = lisa_weight(f)
        elif config == "O5_HLV":
            weight = (2*interp_weight(f,curves["O5_LIGO"],10,4096)
                      +interp_weight(f,curves["O5_Virgo"],10,4096))
        else:
            weight = interp_weight(f,curves[config],5,4096)
        active = weight>0
        # Any common Gram normalization cancels from bias/precision at fixed rho.
        weights = np.sqrt(weight[active]/weight.max())/np.sqrt(length)
        y = {k:v[active]*weights for k,v in spectra.items()}
        norm_nr = np.linalg.norm(y["nr"])
        for label, cols in COLS.items():
            design = np.column_stack([y[k] for k in cols])
            scale = np.linalg.norm(design,axis=0)
            # QR keeps frequency/amplitude covariances at high overtone order.
            Q,R = np.linalg.qr(design/scale,mode="reduced")
            inv_r = np.linalg.inv(R)/scale[:,None]
            coefficients = inv_r@(Q.conj().T@y["v"])
            residual = y["v"]-design@coefficients
            n_orth = np.linalg.norm(residual)
            amp_noise = np.linalg.norm(inv_r[0,:])
            statistical = norm_nr*amp_noise/b
            free_freq = "tu1" in cols
            freq_bias = (1j*c_over_b*coefficients[cols.index("tu1")]) if free_freq else 0j
            freq_error = (norm_nr*np.linalg.norm(inv_r[cols.index("tu1"),:])/b) if free_freq else 0.
            for model,coeff in [("outgoing",coefficients[0]),
                                ("switched_pole_only",coefficients[0]-1)]:
                frac_bias = c*abs(coeff)/b
                frac_complex = c_over_b*coeff
                output.append(dict(detector=config,Mfz_Msun=mass,fit=label,omission=model,
                    taper_width_M=taper,t0_after_peak_M=3,tend_after_peak_M=60,
                    abs_deltaB_over_absB=frac_bias,deltaB_per_C_re=coeff.real,deltaB_per_C_im=coeff.imag,
                    deltaB_over_B_re=frac_complex.real,deltaB_over_B_im=frac_complex.imag,
                    frac_modulus_change_from_fitted_complex_shift=abs(1+frac_complex)-1,
                    delta_Mfomega221_re=freq_bias.real,delta_Mfomega221_im=freq_bias.imag,
                    sigma_Mfomega_each_quadrature_times_rhoRD=freq_error,
                    sigmaB_over_absB_times_rhoRD=statistical,
                    rhoRD_at_one_sigma_B=statistical/frac_bias,
                    rhoRD_at_one_sigma_linearized_modulus=statistical/abs(frac_complex.real),
                    rhoRD_at_unit_residual=norm_nr/(c*n_orth),
                    isolated_221_rho_over_rhoRD=b*np.linalg.norm(y["u1"])/norm_nr))
    return output


def save(filename,rows):
    with (DATA/filename).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    modes = get_qnms()
    print("M_f omega22n",modes)
    nr = np.genfromtxt(DATA/"response_nr22.csv",names=True,delimiter=",")
    cal = np.genfromtxt(DATA/"response_ky_calibration.csv",names=True,delimiter=",")
    all_asds = np.genfromtxt(DATA/"response_design_asd.csv",names=True,delimiter=",",dtype=None,encoding="utf8")
    curves = {k: all_asds[all_asds["design"]==k] for k in np.unique(all_asds["design"])}
    rows = []
    for taper in (0.,1.,2.):
        rows += snr_thresholds(modes,nr,cal,curves,.025,262144,taper)
    default = [r for r in rows if r["taper_width_M"]==1.]
    check = snr_thresholds(modes,nr,cal,curves,.05,65536,1.)
    for r,s in zip(default,check):
        assert (r["fit"],r["omission"],r["detector"]) == (s["fit"],s["omission"],s["detector"])
    print("coarser grid/FFT max relative rhoRD threshold change",
          max(abs(r["rhoRD_at_one_sigma_B"]/s["rhoRD_at_one_sigma_B"]-1) for r,s in zip(default,check)))
    save("response_detector_thresholds.csv",rows)
    snr_rows = []
    for row in default:
        for rho in (5,10,15,20,30,40,50,75,100,150,200,300,500,1000,3000,10000):
            snr_rows.append(dict(detector=row["detector"],fit=row["fit"],omission=row["omission"],
                rho_RD=rho,abs_deltaB_over_absB=row["abs_deltaB_over_absB"],
                fractional_modulus_bias_linearized=row["deltaB_over_B_re"],
                sigmaB_over_absB=row["sigmaB_over_absB_times_rhoRD"]/rho,
                abs_deltaB_over_sigmaB=rho/row["rhoRD_at_one_sigma_B"],
                abs_modulus_bias_over_sigmaB=rho/row["rhoRD_at_one_sigma_linearized_modulus"],
                residual_SNR=rho/row["rhoRD_at_unit_residual"]))
    save("response_bias_snr.csv",snr_rows)
    for r in default:
        if r["fit"] in {"220_221","220_221_free_freq","220_to_224","220_to_224_free_freq221"}:
            print(r["detector"],r["fit"],r["omission"],
                  *(f"{r[k]:.5g}" for k in ("abs_deltaB_over_absB","rhoRD_at_one_sigma_B",
                       "rhoRD_at_unit_residual","isolated_221_rho_over_rhoRD")))


if __name__ == "__main__":
    main()
