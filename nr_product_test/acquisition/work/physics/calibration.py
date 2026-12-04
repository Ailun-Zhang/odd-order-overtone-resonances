"""0305 predictions and first-order remnant-response coefficients, all in final-mass units."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from figure_phase import rotation_from_ky


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data"
LADDER_DIR = (_RELEASE_ROOT / 'spectrum/ladder')
PAIR_DIR = (_RELEASE_ROOT / 'pair_and_models/pair')
CHI = 0.692085
MU = 0.9520  # Matches the source of the adopted Khera-Yang parent calibration
KYSOURCE = "https://arxiv.org/pdf/2610.20547v1"
GIESSOURCE = "https://arxiv.org/pdf/1903.08284v2"
MAYSOURCE = "https://arxiv.org/pdf/2405.18303v2"
CHEUNGSOURCE = "https://arxiv.org/pdf/2310.04489v4"
NRURL = ("https://zenodo.org/records/1215528/files/"
         "SXS%3ABBH%3A0305%2FLev6%2FrhOverM_Asymptotic_GeometricUnits_CoM.h5?download=1")


def read(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / f"physics_{name}.csv").open("w",encoding="utf-8",newline="") as f:
        table = csv.DictWriter(f, fieldnames=rows[0])
        table.writeheader()
        table.writerows(rows)


def number(r, key):
    return complex(float(r[key+"_re"]),float(r[key+"_im"]))


def cart(key, x):
    return {key+"_re": x.real, key+"_im": x.imag}


def spec_derivatives(chi=CHI):
    """Spline the dense supplied spin grid locally. Cross-check with quartic local differences."""
    rows = read(PAIR_DIR/"data/qnm_22_tracks.csv")
    values, derivs, differences = [], [], []
    for n in range(6):
        points = sorted((float(r["chi"]),number(r,"omega")) for r in rows
                        if int(r["n"])==n and 0.60 <= float(r["chi"]) <= 0.78)
        xs, ys = np.array([p[0] for p in points]), np.array([p[1] for p in points])
        spline = CubicSpline(xs,ys)
        near = np.argsort(abs(xs-chi))[:5]
        poly = np.polynomial.Polynomial.fit(xs[near]-chi,ys[near],4)
        if np.any(xs==chi):
            np.testing.assert_allclose(spline(chi),ys[xs==chi][0],atol=1e-14,rtol=0)
        values.append(spline(chi))
        derivs.append(spline(chi,1))
        differences.append(abs(poly.deriv()(0)-spline(chi,1)))
    return np.array(values),np.array(derivs),np.array(differences)


def real_jacobian(w, wp):
    """Map (m,s), with both deficits 'final minus true', to true minus model frequency."""
    return np.array([[w.real,-wp.real],[w.imag,-wp.imag]])


def transfer_constant(K0, A0, B, w, wp):
    """Predict K1 local slope from K0 for a *constant*, shared mass/spin offset."""
    x = 1j*K0/A0
    m,s = np.linalg.solve(real_jacobian(w[0],wp[0]), [x.real,x.imag])
    return m, s, -1j*B*(w[1]*m-wp[1]*s)


def main():
    w, wp, derivative_disagreement = spec_derivatives()
    spectrum = []
    for n, (freq,deriv,discrep) in enumerate(zip(w,wp,derivative_disagreement)):
        spectrum.append(dict(chi=CHI,n=n,**cart("omega",freq),**cart("domega_dchi",deriv),
                             spline_vs_poly_derivative_abs=discrep))
    write("qnm_derivatives_0305",spectrum)
    cal = read(PAIR_DIR/"data/nr_parent_0305.csv")
    a = np.array([number(cal[0],"A0"),number(cal[0],"A1")])
    source_z = read(PAIR_DIR/"data/ky_fig3_table1_check.csv")
    omega_c = 2*w[0] - w[0].conjugate()
    delta = omega_c-w[1]
    D = 1j*delta
    z = number(source_z[0],"tab")
    z_error = float(source_z[0]["spline_abs_err"])
    alpha = -D*z
    kk = alpha*abs(a[0])**2*a[0]
    t, hr, hi = np.loadtxt(LADDER_DIR/"data/response_nr22.csv",delimiter=",",skiprows=1).T
    frame = rotation_from_ky(t,hr+1j*hi)
    phi = frame[0]["phase_KY_to_NR_rad"]
    phase_span = max(abs(row["phase_KY_to_NR_rad"]-phi) for row in frame[1:])
    amp_variants = [float(row["abs_A0"]) for row in cal]
    range_min,range_max = (min(amp_variants)/abs(a[0]))**3,(max(amp_variants)/abs(a[0]))**3
    derivs = []
    kappa = -2*w[0].imag
    ratio_s_m = (6.34-1)*CHI
    for t0 in np.arange(0,20.01,0.5):
        h = a*np.exp(-1j*w[:2]*(t0-3)/MU)
        pred = kk*np.exp(-1j*omega_c*(t0-3)/MU)
        np.testing.assert_allclose(pred,alpha*abs(h[0])**2*h[0],rtol=4e-15)
        base = pred*np.exp(1j*phi)
        derivs.append(dict(t0_Minitial=t0,chi=CHI,calibration_mu=MU,
                           **cart("K_KY_frame",pred),**cart("K_peak_frame",base),
                           **cart("alpha",alpha),pred_abs=abs(pred),
                           pred_abs_min_parent_spread=abs(pred)*range_min,
                           pred_abs_max_parent_spread=abs(pred)*range_max,
                           figure_vs_table_K_abs_difference=abs(pred)*z_error/abs(z),
                           K_table_rounding_upper=abs(D)*abs(h[0])**3*np.sqrt(2)*0.5e-6,
                           frame_subwindow_phase_envelope_rad=phase_span))
    write("prediction_0305",derivs)
    modes = []
    for r in source_z:
        name = r["channel"]
        i,j,k = int(name[0]),int(name[1]),int(name[3])
        omega = w[i]+w[j]-w[k].conjugate()
        n = np.argmin(abs(w.imag-omega.imag))
        zq = number(r,"tab")
        cq = zq*a[i]*a[j]*a[k].conjugate()
        dq = omega-w[n]
        kq = -1j*dq*cq
        modes.append(dict(channel=name,nearest_damping_n=int(n),t0_Minitial=3,
                          **cart("omega_drive",omega),**cart("delta",dq),**cart("z",zq),
                          **cart("C_KY_frame",cq),**cart("K_KY_frame",kq),
                          **cart("C_peak_frame",cq*np.exp(1j*phi)),
                          **cart("K_peak_frame",kq*np.exp(1j*phi)),
                          d_over_gamma=abs(dq)/(-w[n].imag)))
    write("cubic_channels_0305",modes)
    scenarios=[]
    for t0 in [0,3,5,8,10,15,20]:
        h = a*np.exp(-1j*w[:2]*(t0-3)/MU)
        m = 0.0092*np.exp(-kappa*t0/MU)
        s = ratio_s_m*m
        dw = w[:2]*m - wp[:2]*s
        local = -1j*h*dw
        c_abs = 1j*h[0]*dw[0]/kappa
        k_abs = -D*c_abs
        pred = kk*np.exp(-1j*omega_c*(t0-3)/MU)
        mrec,srec,krec = transfer_constant(local[0], h[0], h[1], w, wp)
        np.testing.assert_allclose([mrec,srec,krec],[m,s,local[1]],rtol=1e-13)
        scenarios.append(dict(t0_Minitial=t0,m_deficit_model=m,chi_deficit_model=s,
                              **cart("delta_omega_true_minus_template_0",dw[0]),
                              **cart("delta_omega_true_minus_template_1",dw[1]),
                              **cart("local_K0_KY_frame",local[0]),
                              **cart("local_K1_KY_frame",local[1]),
                              **cart("C_abs_fund_KY_frame",c_abs),
                              **cart("K_abs_fund_KY_frame",k_abs),
                              abs_local_K0=abs(local[0]), abs_local_K1=abs(local[1]),
                              abs_K_abs_fund=abs(k_abs), abs_K_pred=abs(pred),
                              abs_Kabs_over_Kpred=abs(k_abs/pred),
                              phase_Kabs_over_Kpred_rad=np.angle(k_abs/pred),
                              abs_local_K1_over_Kpred=abs(local[1]/pred)))
    write("absorption_0305",scenarios)
    print("omega, domega/dchi",w[:2],wp[:2])
    print("KY +3",kk,"peak frame +3",kk*np.exp(1j*phi),"alpha",alpha)
    print("Fig/Table rel.",z_error/abs(z),"parent range",range_min,range_max)
    print("May scenario and equivalents, +3",scenarios[1])
    M0,M1 = (real_jacobian(w[n],wp[n]) for n in range(2))
    print("kappa, K1/K0 max-min constant bridge incl parent ratio",kappa,
          np.linalg.svd(M1@np.linalg.inv(M0),compute_uv=False)*abs(a[1]/a[0]))
    print("equivalent +3 pure m, pure spin scales |K|/(|B||domega|)",
          *(abs(kk/a[1])/abs(j) for j in [w[1],wp[1]]))
    print("C/B",modes[0]["C_KY_frame_re"]/a[1] + 1j*modes[0]["C_KY_frame_im"]/a[1])
    sources = [
        (PAIR_DIR/"data/qnm_22_tracks.csv","pair design frequencies, exact calibration node","local r4",None),
        (PAIR_DIR/"data/nr_parent_0305.csv","calibration amplitudes, ladder KY and Cheung","KY v1, Cheung v4",KYSOURCE+" | "+CHEUNGSOURCE),
        (LADDER_DIR/"data/response_ky_calibration.csv","KY Fig. 9/10 calibration","arXiv v1",KYSOURCE),
        (PAIR_DIR/"data/ky_fig3_table1_check.csv","published and interpolated couplings","arXiv v1",KYSOURCE),
        (PAIR_DIR/"work/digitize/ky_v1.pdf","phase reference, Table I and groups","arXiv v1",KYSOURCE),
        (LADDER_DIR/"data/response_nr22.csv","peak aligned waveform for phase transfer","Zenodo 1215528 Lev6 N2",NRURL),
        (PAIR_DIR/"work/amplitudes/1903.08284v2.pdf","Giesler Table I (peak amplitude alternative)","arXiv v2",GIESSOURCE)]
    may=OUT/"raw/physics_pages/may_2405.18303v2.pdf"
    if may.exists():
        sources.append((may,"Eq. 9-10 and Fig. 1","arXiv v2",MAYSOURCE))
    rows=[]
    for path,use,version,url in sources:
        b = path.read_bytes()
        relative=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else "../"+path.relative_to(ROOT.parent).as_posix()
        rows.append(dict(file=relative,source=url or "",
                         version=version,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),use=use))
    write("inputs",rows)


if __name__ == "__main__":
    main()
