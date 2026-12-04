"""Detailed frequency, residue and convergence information from the spherical strain."""
import sys
import glob
import json
import numpy as np


def C(v):
    return complex(*v)


def f(z, p=6):
    return "%+.*e%+.*ei" % (p, z.real, p, z.imag)


def main():
    rows = {}
    for fn in glob.glob(sys.argv[1] + "/spin*_radial60x20_*.json"):
        d = json.load(open(fn))
        rows[d["chi"]] = d
    print(" chi       W3                          w220                        w221                        Delta = W3 - w221          W3 - w220                  kappa")
    for chi in sorted(rows):
        d = rows[chi]
        W3, w0, w1 = C(d["W3"]), C(d["overtones"]["0"]["w"]), C(d["w221"])
        eps = np.sqrt(1 - chi * chi); kap = eps / (2 * (1 + eps))
        print(" %-8g %s %s %s %s %s %.6f" % (chi, f(W3, 9), f(w0, 9), f(w1, 9), f(W3 - w1, 6), f(W3 - w0, 6), kap))
    print(" chi       R(2,2,0)                    R(2,2,1)                    R221/R220                   (R221/R220)/(Delta/kappa)")
    for chi in sorted(rows):
        d = rows[chi]
        W3, w1 = C(d["W3"]), C(d["w221"])
        eps = np.sqrt(1 - chi * chi); kap = eps / (2 * (1 + eps))
        R0, R1 = C(d["overtones"]["0"]["R"]), C(d["R"][0])
        q = (R1 / R0) / ((W3 - w1) / kap)
        print(" %-8g %s %s %s %.4f exp(%+.1f deg i)" % (chi, f(R0), f(R1), f(R1 / R0, 5), abs(q), np.degrees(np.angle(q))))
    for c in sys.argv[2:]:
        d = rows[float(c)]
        W3 = C(d["W3"])
        print(" parts at chi = %s:  Z(W3) native = %s" % (c, f(C(d["Z_W3_native"][0]), 6)))
        for n, v in sorted(d["overtones"].items()):
            print("   n=%s  w_22n %s  R %s  R/(W3 - w_22n) %s" % (n, f(C(v["w"]), 9), f(C(v["R"])), f(C(v["part"]), 5)))
        print("   rest (Z - sum of the four parts) %s" % f(C(d["overtone_remainder"]), 5))


if __name__ == "__main__":
    main()
