"""Detailed frequency, residue and convergence information from the spherical strain."""
import sys
import json
import numpy as np


def C(v):
    return complex(*v)


def main():
    rows = []
    for fn in sys.argv[1:]:
        d = json.load(open(fn))
        rows.append((d["chi"], d))
    for chi, d in sorted(rows, key=lambda x: x[0]):
        eps = np.sqrt(1 - chi * chi)
        Z, R, Dp, Zr = C(d["Z_W3_native"][0]), C(d["R"][0]), C(d["Delta_p"]), C(d["Zreg_W3"][0])
        Dl = C(d["Delta"])
        wp, w1 = C(d["w_p"]), C(d["w221"])
        R6 = C(d["R_rho06"][0])
        fit = d["window"]["fits"]["poly1_L2"]
        fq = d["window"]["fits"]["poly2_L2"]
        pv = d["pole_vs_Nt3"]
        print("chi %g (eps %.4f): Z(W3) native = %.6f%+.6fi   Delta_p = W3 - w_p = %.5e%+.5ei" % (chi, eps, Z.real, Z.imag, Dp.real, Dp.imag))
        print("   R = %.5e%+.5ei  (rho 0.6|Delta|: |dR|/|R| %.1e)   -iR = %.3f%+.3fi (1e-4)   K = -i Delta Z = %.3f%+.3fi (1e-4)" % (
            R.real, R.imag, abs(R6 - R) / abs(R), (-1j * R).real * 1e4, (-1j * R).imag * 1e4, (-1j * Dl * Z).real * 1e4, (-1j * Dl * Z).imag * 1e4))
        print("   R/Delta_p = %.6f%+.6fi   Zreg(W3) = %.6f%+.6fi   |R/Delta_p|/|Z| = %.3f  |Zreg|/|Z| = %.3f   eps|R/Delta_p| = %.3f  eps|Zreg| = %.3f" % (
            (R / Dp).real, (R / Dp).imag, Zr.real, Zr.imag, abs(R / Dp) / abs(Z), abs(Zr) / abs(Z), eps * abs(R / Dp), eps * abs(Zr)))
        print("   w_p - w221(Leaver) = %.2e%+.2ei (%.1e of |Delta|); Nt3 scan of the l=2 pole (|w_p - w221|/|Delta|): %s" % (
            (wp - w1).real, (wp - w1).imag, abs(wp - w1) / abs(Dl), ", ".join("%s: %.1e" % (k, abs(C(v)) / abs(Dl)) for k, v in sorted(pv.items(), key=lambda x: int(x[0])))))
        print("   window |w - w_p| = %s |Delta|: single pole + linear bg: R %.5e%+.5ei, Zreg(W3) %.6f%+.6fi, rel. residual rms %.1e max %.1e; + quadratic: max %.1e" % (
            d["window"]["s"], fit["R"][0], fit["R"][1], fit["Zreg_W3"][0], fit["Zreg_W3"][1], fit["rel_rms"], fit["rel_max"], fq["rel_max"]))
        if "fixedT" in d:
            RT = C(d["fixedT"]["R"][0])
            print("   fixed-T continuation: R221 = %.5e%+.5ei (= fixed-g x %.3f exp(%+.1f deg i));  R/Delta_p = %.3f%+.3fi, Zreg(W3) = %.3f%+.3fi, |R/Delta_p|/|Z| = %.2f" % (
                RT.real, RT.imag, abs(RT / R), np.degrees(np.angle(RT / R)), (RT / Dp).real, (RT / Dp).imag, (Z - RT / Dp).real, (Z - RT / Dp).imag, abs(RT / Dp) / abs(Z)))
        if "overtones" in d:
            ov = d["overtones"]
            kap = eps / (2 * (1 + eps))
            parts = "  ".join("n=%s %+.3f%+.3fi" % (n, C(v["part"]).real, C(v["part"]).imag) for n, v in sorted(ov.items()))
            rem = C(d["overtone_remainder"])
            print("   modal parts R_n/(W3-w_n): %s ; rest %+.3f%+.3fi" % (parts, rem.real, rem.imag))
            R0 = C(ov["0"]["R"])
            q = (R / R0) / (Dl / kap)
            print("   R220 = %.5f%+.5fi ; R221/R220 = %.4e%+.4ei = (Delta/kappa) x %.3f exp(%+.1f deg i) ; W3-w220 = %.5f%+.5fi, kappa %.5f" % (
                R0.real, R0.imag, (R / R0).real, (R / R0).imag, abs(q), np.degrees(np.angle(q)), (C(d["W3"]) - C(ov["0"]["w"])).real, (C(d["W3"]) - C(ov["0"]["w"])).imag, kap))
        if "bands" in d:
            b = d["bands"]
            lab = ["[0,eps)", "[eps,1)", "[1,1/eps)", "[1/eps,10/eps)", "[10/eps,inf)"]
            print("   bands of |r-r+|: residue R_k (|R_k|/|R|) and background Zreg_k(W3) (|.|/|Zreg|):")
            for k, lb in enumerate(lab):
                Rk, Zk = C(b["R"][k]), C(b["Zreg_W3"][k])
                print("     %-15s R_k %+.3e%+.3ei (%8.1f)   Zreg_k %+.4f%+.4fi (%8.1f)" % (lb, Rk.real, Rk.imag, abs(Rk) / abs(R), Zk.real, Zk.imag, abs(Zk) / abs(Zr)))


if __name__ == "__main__":
    main()
