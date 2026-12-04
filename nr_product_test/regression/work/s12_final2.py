"""Tabulate the extended overtone test of Sec. S12. Use fixed quadratic couplings at the spins in work/q66_theory.json and the model-family estimate from s6_final.json otherwise.
Writes figure_data/final_table.csv (+ ../figure_data.csv), figure_data/scan_z66_L66.csv, anatomy_<sim>_L66.csv.
Usage: python -B s12_final2.py
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv, json
from s11_lin66 import *  # noqa: F401,F403
FD = WORK.parent / "figure_data"; old = json.loads((WORK / "s6_final.json").read_text(encoding="utf-8"))
W0 = {"0001": 10, "0005": 10, "0006": 10, "0007": 10, "0305": 8, "0002": 10, "0003": 12, "0004": 14}; ZS = Z66_000[0.0]
rows, scan, summary = [], [], {}


def recorded_type(S, t0):
    """The free-quadratic comparison estimator at one start time: N6 = 3, (7,6,0), constant, FREE quadratic coupling on
    h22 h44 (+ fixed-ratio h33^2), h22^3 with one coupling, Z66 = c + Q R44 with R44 from the same-window fit of h44 (N4 = 3)."""
    msk = S.mask(t0); h22, h44, h66, h33 = S.h(2, 2), S.h(4, 4), S.h(6, 6), S.h(3, 3)
    R44s = lsq(h44, msk, [S.e((4, 4, n)) for n in range(4)] + [S.e((5, 4, 0)), h22 ** 2])[0][-1]
    c, _ = lsq(h66, msk, [S.e((6, 6, n)) for n in range(4)] + [S.e((7, 6, 0)), S.one, h22 * h44 + (RHO33 * h33 ** 2 if S.odd else 0), h22 ** 3])
    return c[-1] + c[-2] * R44s


print("sim   estimator   |Z66| +- err      arg +- err      ratio, dphase   (68% range ratio; phase; variant % lower-res / 2nd radius; |M6=2 - M6=1| %)")
for name in ORDER:
    S = Sim(name); zt = z66_theory(S.chi); o = old[name]; t0s = list(range(W0[name] - 2, W0[name] + 11, 2))
    if theory(S.chi) is not None:
        r = run(S, t0s, verbose=False); md, lo, hi, pl, ph = r[(1, True)]; m2 = r[(2, True)][0]
        mv = [run(Sim(name, variant=i), t0s, M6s=(1,), verbose=False)[(1, True)][0] for i in (0, 1)]
        svs = [abs(x - md) for x in mv]; sv = max(svs)
        em = float(np.sqrt(((hi - lo) / 2) ** 2 + sv ** 2 + (abs(m2) - abs(md)) ** 2)) * abs(zt)
        ep = float(np.sqrt(((ph - pl) / 2) ** 2 + np.degrees(sv) ** 2 + (ang(m2) - ang(md)) ** 2))
        z = md * zt; est = "L66-0"; lo_a, hi_a = lo * abs(zt), hi * abs(zt); pl_a, ph_a = pl + ang(zt), ph + ang(zt)
        print(f"{name}  {est}  {abs(z):.5f} +- {em:.5f}  {ang(z):+.2f} +- {ep:.2f}   {abs(md):.4f}, {ang(md):+.2f}   ({lo:.3f}-{hi:.3f}; {pl:+.1f}..{ph:+.1f}; {100*svs[0]:.2f} / {100*svs[1]:.2f}; {100*abs(abs(m2)-abs(md)):.2f})")
        summary[name] = dict(chi=S.chi, theory=[zt.real, zt.imag], ratio=abs(md), dphase_deg=float(ang(md)), ratio_lo68=float(lo), ratio_hi68=float(hi), dphase_lo68=float(pl), dphase_hi68=float(ph),
                             half_spread_mod=float((hi - lo) / 2), half_spread_deg=float((ph - pl) / 2), variant_lower_resolution=float(svs[0]), variant_second_radius=float(svs[1]),
                             ratio_M6_2=abs(m2), dphase_M6_2=float(ang(m2)), err_ratio=em / abs(zt), err_deg=ep, final=[z.real, z.imag], err_abs=em, t0s=t0s)
        y, Tq, T3, q00 = setup(S); e = S.e
        for t0 in range(6, 27, 2):
            zrec = recorded_type(S, t0) / zt
            for N6 in (3, 4, 5):
                v = []
                for M6 in (0, 1, 2):
                    lin = [e((6, 6, n)) for n in range(N6 + 1)] + [e((7, 6, n)) for n in range(M6 + 1)] + [S.one]
                    v.append(lsq(y - q00 * Tq, S.mask(t0), lin + [T3])[0][-1] / zt)
                scan.append([name, f"{S.chi:.6f}", N6, t0] + [f"{f(x):.4f}" for x in v for f in (abs, ang)] + [f"{abs(zrec):.4f}", f"{ang(zrec):.4f}"])
        if name == "0001":
            lin = [e((6, 6, n)) for n in range(5)] + [e((7, 6, 0)), e((7, 6, 1)), S.one]; msk = S.mask(8); res = {}
            for lab, zf in (("nocubic", 0j), ("schw", ZS), ("kerr", zt), ("free", None)):
                if zf is None:
                    c, rms, rr = lsq(y - q00 * Tq, msk, lin + [T3], return_resid=True)
                else:
                    c, rms, rr = lsq(y - q00 * Tq - zf * T3, msk, lin, return_resid=True)
                    ck = c if lab == "kerr" else locals().get("ck")
                res[lab] = (rms, rr)
            linp = sum(ck[i] * lin[i] for i in range(len(lin))); quadp = S.h(6, 6) - y + q00 * Tq; cubp = zt * T3
            with open(FD / "anatomy_0001_L66.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["t_Mi", "abs_h66", "abs_linear", "abs_quadratic_theory", "abs_cubic_kerr", "abs_res_nocubic", "abs_res_schw", "abs_res_kerr", "abs_res_free"])
                for i in np.where((S.t >= 0) & (S.t <= 70))[0]:
                    j = int(np.sum(msk[:i])) if msk[i] else None
                    w.writerow([f"{S.t[i]:.2f}"] + [f"{abs(x[i]):.4e}" for x in (S.h(6, 6), linp, quadp, cubp)] + [(f"{abs(res[l][1][j]):.4e}" if j is not None else "") for l in ("nocubic", "schw", "kerr", "free")])
            rr2 = {t0: [float(lsq(y - q00 * Tq - zf * T3, S.mask(t0), lin)[1]) for zf in (0j, ZS, zt)] + [float(lsq(y - q00 * Tq, S.mask(t0), lin + [T3])[1])] for t0 in (6, 8, 10, 12)}
            print("   0001 residual rms with ALL second-order couplings fixed (no cubic, Schwarzschild, Kerr, free) at t0 = 6/8/10/12: " + " | ".join(", ".join(f"{x:.3e}" for x in v) for v in rr2.values()))
            print("   ratios none/Kerr and Schwarzschild/Kerr at t0 = 6/8/10/12: " + " | ".join(f"{v[0]/v[2]:.1f}, {v[1]/v[2]:.1f}" for v in rr2.values()))
            summary[name]["residual_rms_t0_6_8_10_12"] = {str(k): v for k, v in rr2.items()}
    else:
        z = complex(*o["family_median"]); em, ep = o["err_mod"], o["err_arg_deg"]; est = "family"; lo_a, hi_a, pl_a, ph_a = o["mod_lo"], o["mod_hi"], o["arg_lo"], o["arg_hi"]
        print(f"{name}  {est} {abs(z):.5f} +- {em:.5f}  {ang(z):+.2f} +- {ep:.2f}   {abs(z)/abs(zt):.3f}, {ang(z/zt):+.2f}")
    zr = complex(*o["recorded"])
    rows.append([f"SXS:BBH_ExtCCE:{name}" if name != "0305" else "SXS:BBH:0305", S.binary, f"{S.chi:.6f}", f"{S.mf:.6f}", f"{abs(zr):.5f}", f"{ang(zr):.2f}", est, f"{abs(z):.5f}", f"{em:.5f}", f"{lo_a:.5f}", f"{hi_a:.5f}",
                 f"{ang(z):.2f}", f"{ep:.2f}", f"{pl_a:.2f}", f"{ph_a:.2f}", f"{zt.real:.7f}", f"{zt.imag:.7f}", f"{abs(zt):.5f}", f"{ang(zt):.2f}", f"{abs(z)/abs(zt):.4f}", f"{ang(z/zt):.2f}"])
head = ["simulation", "binary", "chi_f", "Mf_over_M", "recorded_abs_Z66", "recorded_arg_deg", "final_estimator", "final_abs_Z66", "final_err_abs", "final_abs_lo68", "final_abs_hi68", "final_arg_deg",
        "final_err_arg_deg", "final_arg_lo68", "final_arg_hi68", "theory_re", "theory_im", "theory_abs", "theory_arg_deg", "final_over_theory", "final_minus_theory_arg_deg"]
for fn in (FD / "final_table.csv", WORK.parent / "figure_data.csv"):
    with open(fn, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(head); w.writerows(rows)
with open(FD / "scan_z66_L66.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["sim", "chi_f", "N6", "t0_Mi", "M6_0_ratio", "M6_0_dphase_deg", "M6_1_ratio", "M6_1_dphase_deg", "M6_2_ratio", "M6_2_dphase_deg", "recorded_ratio", "recorded_dphase_deg"]); w.writerows(scan)
clean = [summary[k] for k in ("0001", "0002", "0003", "0004") if k in summary]
if len(clean) == 4:
    rr = np.array([c["ratio"] for c in clean]); pp = np.array([c["dphase_deg"] for c in clean])
    print(f"   equal-spin runs 0001-0004: ratio mean {rr.mean():.4f}, scatter (std) {rr.std():.4f}; phase difference mean {pp.mean():+.2f}, scatter {pp.std():.2f} deg")
    summary["_equal_spin"] = dict(ratio_mean=float(rr.mean()), ratio_std=float(rr.std()), dphase_mean=float(pp.mean()), dphase_std=float(pp.std()))
(WORK / "s12_final2.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print("wrote final_table.csv, figure_data.csv, scan_z66_L66.csv, anatomy_0001_L66.csv, work/s12_final2.json")
