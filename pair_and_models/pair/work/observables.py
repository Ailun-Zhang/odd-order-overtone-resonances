"""Spin- and binary-dependent projections of the 00c0 cubic channel in H22."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
from scipy.interpolate import CubicSpline

from poles import DATA, KY, R3, Spectrum, csv_rows, fields, omega_drive, pair, write_csv


def ky_parents():
    cal = csv_rows(R3 / "data" / "response_ky_calibration.csv")[0]
    A = float(cal["A220"]) * np.exp(1j*float(cal["theta220_rad"]))
    B = float(cal["A221"]) * np.exp(1j*(float(cal["theta220_rad"])+float(cal["theta221_minus_theta220_rad"])))
    return A, B


class Response:
    def __init__(self):
        self.spectrum = Spectrum()
        self.params = {(r["model"],r["parameter"]): pair(r,"value")
                       for r in csv_rows(DATA / "pole_parameters.csv") if r["channel"]=="00c0"}
        z = [r for r in csv_rows(DATA / "ky_fig3_z22.csv") if r["channel"]=="00c0"]
        self.z_grid = np.array([float(r["chi"]) for r in z])
        self.z_spline = CubicSpline(self.z_grid, [pair(r,"z") for r in z], extrapolate=False)
        self.z_table = pair(next(r for r in csv_rows(DATA / "ky_fig3_table1_check.csv")
                                 if r["channel"]=="00c0"), "tab")

    def at(self, chi, model):
        w = self.spectrum.at(chi)
        drive = omega_drive(w, "00c0")
        D = 1j*(drive-w[1])
        s = self.params[model,"s_at_ky"] + self.params.get((model,"ds_dchi"),0.0)*(chi-KY)
        reg = self.params[model,"r"]
        fit = reg - s/D
        if np.isclose(chi,KY,rtol=0,atol=1e-10):
            z, label = self.z_table, "KY_Table_I"
        elif chi <= .8:
            node = np.min(abs(self.z_grid-chi)) < 1e-10
            z, label = complex(self.z_spline(chi)), ("KY_Fig3_vertex" if node else "KY_Fig3_spline")
        else:
            z, label = fit, "fit_extrapolation"
        return w, D, s, reg, fit, z, label


def projections(w, time_end=60., step=.025):
    tau = np.linspace(0,time_end,round(time_end/step)+1)
    weights = np.ones(len(tau))
    weights[[0,-1]] = 1/np.sqrt(2)  # Trapezoid quadrature; common dt cancels.
    u0 = np.exp(-1j*w[0]*tau)*weights
    u = np.exp(-1j*w[1]*tau)*weights
    D = 1j*(omega_drive(w, "00c0") - w[1])
    v = u*np.exp(-D*tau)
    R = -u*np.expm1(-D*tau)/D if D != 0 else u*tau
    def cond(cols):
        X = np.column_stack(cols)
        return np.linalg.cond(X),np.linalg.cond(X/np.linalg.norm(X,axis=0))
    ksplit, ksplit_norm = cond([u,v])
    kreg, kreg_norm = cond([u,R])
    absorb = np.vdot(u,v)/np.vdot(u,u)
    coeff_221 = np.linalg.lstsq(np.column_stack([u,u0]),v,rcond=None)[0][0]
    return dict(cond_split=ksplit,cond_regular=kreg,cond_split_unit=ksplit_norm,
                cond_regular_unit=kreg_norm,**fields("fixed221_deltaB_per_C",absorb),
                **fields("fixed220_221_deltaB_per_C",coeff_221))


def row(response, chi, A, B, model, scenario, q, mf_over_m, proj):
    w,D,s,reg,fit,z,zsource = response.at(chi,model)
    P = abs(A)**2*A
    N = s*P
    C = z*P
    K = -D*C
    dw = 1j*N/B
    dw_eff = 1j*K/B
    corr = (-2*w[1].imag/(-2*w[1].imag+D))**2  # isolated, infinite white window
    out = dict(chi=chi,q=q,mf_over_m=mf_over_m,scenario=scenario,model=model,
               **fields("A0",A),**fields("B_proxy",B),ratio_absB_over_absA=abs(B/A),
               phase_A_over_B_rad=np.angle(A/B),coupling_source=zsource,extrapolated=int(chi>.8),
               **fields("omega1",w[1]),**fields("D",D),**fields("s",s),**fields("r",reg),
               **fields("z_fit",fit),**fields("z_total",z),**fields("N_pole",N),
               **fields("K_total",K),**fields("C_over_B",C/B),
               abs_C_over_B=abs(C/B),abs_pole_C_over_B=abs(N/(D*B)),
               abs_fixed221_deltaB_over_B=abs(pair(proj,"fixed221_deltaB_per_C")*C/B),
               abs_fixed220_221_deltaB_over_B=abs(pair(proj,"fixed220_221_deltaB_per_C")*C/B),
               **fields("domega_pole",dw),**fields("domega_pole_over_gamma",dw/(-w[1].imag)),
               delta_f_over_f=dw.real/w[1].real,delta_gamma_over_gamma=dw.imag/w[1].imag,
               **fields("domega_total",dw_eff),**fields("domega_total_over_gamma",dw_eff/(-w[1].imag)),
               total_delta_f_over_f=dw_eff.real/w[1].real,total_delta_gamma_over_gamma=dw_eff.imag/w[1].imag,
               **fields("domega_pole_white_projected",dw*corr),**fields("domega_total_white_projected",dw_eff*corr))
    # Alternative interpretation of the input: B is the coefficient of u in Bu+Cv.
    # KY's joint fit supplies this coefficient. In the other scenarios it is assumed.
    Bpair = B+C
    dw_pair = 1j*K/Bpair
    out.update(**fields("Bpair_dressed",Bpair),**fields("domega_pair_dressed",dw_pair),
               pair_delta_f_over_f=dw_pair.real/w[1].real,
               pair_delta_gamma_over_gamma=dw_pair.imag/w[1].imag,
               pair_input="KY_joint_split" if scenario=="KY_0305" else "assumed_split")
    return out


def main():
    response = Response()
    scan = np.unique(np.r_[np.arange(30,96)/100,KY])
    anchor_A, anchor_B = ky_parents()
    phase = np.angle(anchor_B/anchor_A)
    ratios = csv_rows(DATA / "nr_parent_spin_ratio.csv")
    ratios = {round(float(r["chi"]),8):float(r["ratio_3M"]) for r in ratios}
    conditions,output = [],[]
    projections_by_spin = {}
    for chi in scan:
        w = response.spectrum.at(chi)
        proj = projections(w)
        projections_by_spin[chi] = proj
        D = 1j*(omega_drive(w,"00c0")-w[1])
        conditions.append(dict(chi=chi,t_start_Mf=0,t_end_Mf=60,dt_Mf=.025,
                               **fields("D",D),abs_D_over_gamma=abs(D)/(-w[1].imag),**proj))
        ratio = ratios[round(chi,8)]
        for name,b_over_a in [("Cheung_ratio_KY_A_phase",ratio),
                              ("KY_amplitudes_fixed",abs(anchor_B/anchor_A)),
                              ("ratio_scan_0.5",0.5),("ratio_scan_1",1.),("ratio_scan_2",2.),("ratio_scan_4",4.)]:
            A = abs(anchor_A)+0j
            B = A*b_over_a*np.exp(1j*phase)
            for model in ("constant","linear"):
                output.append(row(response,chi,A,B,model,name,"",.952,proj))
    for model in ("constant","linear"):
        output.append(row(response,KY,anchor_A,anchor_B,model,"KY_0305","",.952,projections_by_spin[KY]))
    for binary in csv_rows(DATA / "nr_parent_family.csv"):
        chi = float(binary["chi"])
        w = response.spectrum.at(chi)
        proj = projections(w)
        for model in ("constant","linear"):
            output.append(row(response,chi,pair(binary,"A0"),pair(binary,"A1"),model,
                "Cheung_nonspinning_family",float(binary["q"]),float(binary["mf_over_m"]),proj))
    write_csv("condition_numbers.csv",conditions)
    write_csv("delta_omega221_vs_spin.csv",output)
    print("Condition / response rows",len(conditions),len(output))


if __name__ == "__main__":
    main()
