"""Product-coefficient controls across fitting models.
The family estimate is the median over 84 fits = 4 models x N6 in {3,4,5} x 7 start times
(w0-2 .. w0+10), uncertainty = half the central 68% range of |Z| and arg Z, in quadrature with the variant shift of the median.
Writes  figure_data/final_table.csv, scan_z66.csv, scan_r44.csv, rivals.csv, anatomy_<sim>.csv  and work/s6_final.json.
Usage: python -B s6_final.py
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv, json
from reg import *  # noqa: F401,F403
from s4_apply import frozen, recorded, FROZEN

FD = WORK.parent / "figure_data"; FD.mkdir(exist_ok=True)
MODELS = ["ot3", "ad+ot3", "aab+ot3", "ad+aab+ot3"]
W0 = {"0001": 10, "0005": 10, "0006": 10, "0007": 10, "0305": 8, "0002": 10, "0003": 12, "0004": 14}
QRATIO = {"0001": 1.0, "0005": 1.0, "0006": 1.0, "0007": 1.0, "0305": 1.2212, "0002": 1.0, "0003": 1.0, "0004": 1.0}
ZS = Z66_000[0.0]
ang = lambda z: float(np.degrees(np.angle(z)))


def family(S, P, w0):
    return {(m, N6, t0): fit66(S, P, t0, N6, m)[0][-1] for m in MODELS for N6 in (3, 4, 5) for t0 in range(w0 - 2, w0 + 11, 2)}


def cmedian(v):
    v = np.asarray(v); return complex(np.median(v.real), np.median(v.imag))


def base_recorded_type(S, t0):
    """Unchanged estimator at one start time: N6 = 3, same-t0 R44 (N4 = 3)."""
    msk = S.mask(t0); h22, h44, h66, h33 = S.h(2, 2), S.h(4, 4), S.h(6, 6), S.h(3, 3)
    R44s = lsq(h44, msk, [S.e((4, 4, n)) for n in range(4)] + [S.e((5, 4, 0)), h22 ** 2])[0][-1]
    c, _ = lsq(h66, msk, [S.e((6, 6, n)) for n in range(4)] + [S.e((7, 6, 0)), S.one, h22 * h44 + (RHO33 * h33 ** 2 if S.odd else 0), h22 ** 3])
    return c[-1] + c[-2] * R44s


out = {}; rows_final = []; rows_scan = []; rows_r44 = []; rows_riv = []
print("sim   chi_f   theory            | family median: |Z|, arg | ratio, dphase | 68% range ratio, dphase | s_var % | recorded | six-fit control")
for name in ORDER:
    S = Sim(name); P = Parents(S); zt = z66_theory(S.chi); w0 = W0[name]
    F = family(S, P, w0); v = np.array(list(F.values())); zm = cmedian(v)
    lo, hi = np.percentile(abs(v), [16, 84]); plo, phi = np.percentile(np.degrees(np.angle(v)), [16, 84])
    zv = [cmedian(list(family(V, Parents(V), w0).values())) for V in (Sim(name, variant=0), Sim(name, variant=1))]
    s_var = max(abs(x - zm) for x in zv) / abs(zm); s_var_ph = max(abs(ang(x / zm)) for x in zv)
    e_mod = float(np.hypot((hi - lo) / 2, s_var * abs(zm))); e_ph = float(np.hypot((phi - plo) / 2, s_var_ph))
    zr = recorded(S, P); zf = frozen(S, P).mean()
    out[name] = dict(chi=S.chi, mf=S.mf, binary=S.binary, theory=[zt.real, zt.imag], family_median=[zm.real, zm.imag], mod=abs(zm), arg_deg=ang(zm),
                     mod_lo=lo, mod_hi=hi, arg_lo=plo, arg_hi=phi, err_mod=e_mod, err_arg_deg=e_ph, s_var=s_var, s_var_ph_deg=s_var_ph,
                     recorded=[zr.real, zr.imag], frozen=[zf.real, zf.imag], w0=w0, n_fits=len(v))
    print(f"{name}  {S.chi:.4f}  {fmt5(zt)} | {abs(zm):.5f}, {ang(zm):+.2f} | {abs(zm)/abs(zt):.3f}, {ang(zm/zt):+.2f} | {lo/abs(zt):.3f}-{hi/abs(zt):.3f}, {plo-ang(zt):+.1f}..{phi-ang(zt):+.1f}"
          f" | {100*s_var:.2f} | {abs(zr)/abs(zt):.3f},{ang(zr/zt):+.1f} | {abs(zf)/abs(zt):.3f},{ang(zf/zt):+.1f}")
    rows_final.append([f"SXS:BBH_ExtCCE:{name}" if name != "0305" else "SXS:BBH:0305", S.binary, f"{S.chi:.6f}", f"{S.mf:.6f}",
                       f"{abs(zr):.5f}", f"{ang(zr):.2f}", f"{abs(zm):.5f}", f"{e_mod:.5f}", f"{lo:.5f}", f"{hi:.5f}", f"{ang(zm):.2f}", f"{e_ph:.2f}", f"{plo:.2f}", f"{phi:.2f}",
                       f"{abs(zf):.5f}", f"{ang(zf):.2f}", f"{zt.real:.7f}", f"{zt.imag:.7f}", f"{abs(zt):.5f}", f"{ang(zt):.2f}", f"{abs(zm)/abs(zt):.4f}", f"{ang(zm/zt):.2f}"])
    # (i) start-time scans: before (unchanged estimator) and after (family: median and 16-84% over 12 fits per t0)
    for t0 in range(4, 31, 2):
        zb = base_recorded_type(S, t0)
        fv = np.array([fit66(S, P, t0, N6, m)[0][-1] for m in MODELS for N6 in (3, 4, 5)]); zc = cmedian(fv)
        a16, a84 = np.percentile(abs(fv), [16, 84]); p16, p84 = np.percentile(np.degrees(np.angle(fv / zt)), [16, 84])
        z4 = fit66(S, P, t0, 4, "ad+aab+ot3")[0][-1]
        rows_scan.append([name, f"{S.chi:.6f}", t0, f"{abs(zb)/abs(zt):.4f}", f"{ang(zb/zt):.2f}", f"{abs(zc)/abs(zt):.4f}", f"{ang(zc/zt):.2f}",
                          f"{a16/abs(zt):.4f}", f"{a84/abs(zt):.4f}", f"{p16:.2f}", f"{p84:.2f}", f"{abs(z4)/abs(zt):.4f}", f"{ang(z4/zt):.2f}", f"{abs(S.h(2,2)[np.argmin(abs(S.t-t0))]):.4f}"])
    # (iv) R44 scans: unchanged (N4 = 3) and corrected (ab+ot, N4 = 5)
    for t0 in range(4, 37, 2):
        rb = fit44(S, P, t0, 3, "base")[0][-1] / P.R00; rc = fit44(S, P, t0, 5, "ab+ot")[0][-1] / P.R00; r5 = fit44(S, P, t0, 5, "base")[0][-1] / P.R00
        rows_r44.append([name, f"{S.chi:.6f}", t0, f"{abs(rb):.4f}", f"{ang(rb):.2f}", f"{abs(r5):.4f}", f"{ang(r5):.2f}", f"{abs(rc):.4f}", f"{ang(rc):.2f}"])
    # (ii) rivals in the same normalization
    nu = QRATIO[name] / (1 + QRATIO[name]) ** 2
    pn = 54 * (1 - 5 * nu + 5 * nu ** 2) / (5 * np.sqrt(143) * 4 * nu ** 2 * 16 * np.pi / 5) * S.mf ** 2
    raw = {x: S.h(6, 6)[np.argmin(abs(S.t - x))] / S.h(2, 2)[np.argmin(abs(S.t - x))] ** 3 for x in (-30, -20, 0)}
    wrong = Z66_000[0.8578] if S.chi < 0.72 else Z66_000[0.692085]
    for lab, z in [("NR family median", zm), ("NR recorded (unchanged estimator)", zr), ("NR six-fit corrected estimator", zf), ("zero", 0j), ("Schwarzschild third order", ZS),
                   ("Kerr third order, remnant spin", zt), ("Kerr third order, wrong spin (%.4f)" % (0.8578 if S.chi < 0.72 else 0.692085), wrong), ("Kerr third order, chi = 0.4716", Z66_000[0.4716]),
                   ("leading post-Newtonian inspiral ratio (modulus)", pn), ("NR raw h66/h22^3 at t = -30 M", raw[-30]), ("NR raw h66/h22^3 at t = -20 M", raw[-20]), ("NR raw h66/h22^3 at the peak", raw[0])]:
        z = complex(z); rows_riv.append([name, f"{S.chi:.6f}", lab, f"{z.real:.6f}", f"{z.imag:.6f}", f"{abs(z):.5f}", f"{ang(z) if abs(z) > 0 else 0:.2f}"])
    # (iii) anatomy for two simulations
    if name in ("0001", "0004"):
        t0a, N6a = (8, 4) if name == "0001" else (12, 4)
        h22, h66 = S.h(2, 2), S.h(6, 6); msk = S.mask(t0a); cols = cols66(S, P, N6a, "ot3"); lin, quad, T3 = cols[:-2], cols[-2], cols[-1]
        res = {}
        for lab, zfix in (("nocubic", 0j), ("kerr", zt), ("schw", ZS), ("free", None)):
            if zfix is None:
                c, rms, r = lsq(h66, msk, lin + [quad, T3], return_resid=True); parts = c
            else:
                c, rms, r = lsq(h66 - zfix * T3, msk, lin + [quad], return_resid=True)
                if lab == "kerr":
                    ck = c
            res[lab] = (rms, r)
        linp = sum(ck[i] * lin[i] for i in range(len(lin))); quadp = ck[-1] * quad; cubp = zt * T3
        with open(FD / f"anatomy_{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["t_Mi", "abs_h66", "abs_linear", "abs_quadratic", "abs_cubic_kerr", "abs_res_nocubic", "abs_res_kerr_fixed", "abs_res_schw_fixed", "abs_res_free",
                                            "re_h66", "im_h66", "re_linear", "im_linear", "re_quadratic", "im_quadratic", "re_cubic", "im_cubic"])
            tm = S.t[msk]; k = 0
            for i in np.where((S.t >= 0) & (S.t <= 70))[0]:
                inm = msk[i]; j = int(np.sum(msk[:i])) if inm else None
                w.writerow([f"{S.t[i]:.2f}", f"{abs(h66[i]):.4e}", f"{abs(linp[i]):.4e}", f"{abs(quadp[i]):.4e}", f"{abs(cubp[i]):.4e}"]
                           + [(f"{abs(res[l][1][j]):.4e}" if inm else "") for l in ("nocubic", "kerr", "schw", "free")]
                           + [f"{x:.5e}" for z in (h66[i], linp[i], quadp[i], cubp[i]) for x in (z.real, z.imag)])
        out[name]["anatomy"] = dict(t0=t0a, N6=N6a, rms={l: float(res[l][0]) for l in res}, Q=[ck[-1].real, ck[-1].imag])
        rr = {}
        for t0 in (4, 6, 8, 10, 12):
            m2 = S.mask(t0); rr[t0] = [float(lsq(h66 - zf_ * T3, m2, lin + [quad])[1]) for zf_ in (0j, ZS, zt)] + [float(lsq(h66, m2, lin + [quad, T3])[1])]
        out[name]["fixed_coupling_rms"] = rr
        print(f"   anatomy {name} (t0 = {t0a}, N6 = {N6a}): rms no cubic {res['nocubic'][0]:.2e}, Schwarzschild {res['schw'][0]:.2e}, Kerr {res['kerr'][0]:.2e}, free {res['free'][0]:.2e};"
              f" fixed-coupling rms (none, Schw, Kerr, free) at t0 = 4..12: " + " | ".join(f"{t0}: " + ", ".join(f"{x:.1e}" for x in v) for t0, v in rr.items()))


def wcsv(fn, head, rows):
    with open(FD / fn, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(head); w.writerows(rows)


wcsv("final_table.csv", ["simulation", "binary", "chi_f", "Mf_over_M", "recorded_abs_Z66", "recorded_arg_deg", "final_abs_Z66", "final_err_abs", "final_abs_lo68", "final_abs_hi68",
                         "final_arg_deg", "final_err_arg_deg", "final_arg_lo68", "final_arg_hi68", "frozen_abs_Z66", "frozen_arg_deg", "theory_re", "theory_im", "theory_abs", "theory_arg_deg",
                         "final_over_theory", "final_minus_theory_arg_deg"], rows_final)
wcsv("scan_z66.csv", ["sim", "chi_f", "t0_Mi", "before_ratio", "before_dphase_deg", "after_median_ratio", "after_median_dphase_deg", "after_ratio_lo68", "after_ratio_hi68",
                      "after_dphase_lo68", "after_dphase_hi68", "twocolumn_N4_ratio", "twocolumn_N4_dphase_deg", "abs_h22_at_t0"], rows_scan)
wcsv("scan_r44.csv", ["sim", "chi_f", "t0_Mi", "before_N4_3_ratio", "before_N4_3_dphase_deg", "base_N4_5_ratio", "base_N4_5_dphase_deg", "after_N4_5_ratio", "after_N4_5_dphase_deg"], rows_r44)
wcsv("rivals.csv", ["sim", "chi_f", "quantity", "re", "im", "abs", "arg_deg"], rows_riv)
(WORK / "s6_final.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote figure_data/*.csv and work/s6_final.json")
