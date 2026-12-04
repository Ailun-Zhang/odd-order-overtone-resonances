"""All-digit reference numbers of the validation case (chi = 0.8, small resolution)."""
import json
import numpy as np
D = "../data/"
p = json.load(open(D + "parents_chi0.8000.json"))["0"]
print("parents w220 %.16e %.16e  cU %.16e %.16e" % (p["w"][0], p["w"][1], p["cU"][0], p["cU"][1]))
w = np.load(D + "w1d_chi0.8000_n00_bt-50_Nt24_Nl32_scri.npz")
for k in ("f1_0_88_2", "f1_1_-88_2", "f1_2_88_3", "f1_0_-88_4"):
    z = complex(w[k]); print("w1d %s %.16e %.16e" % (k, z.real, z.imag))
for tag, f in (("m4", "X_n6_m4_n0_chi0.8000_b-50_N16_10_u02.json"), ("m0 lip-88", "X_n6w_m0_n0_chi0.8000_b-50_N24_8_lip-88_u02s.json")):
    d = json.load(open(D + f)); print("%s lsres %s" % (tag, " ".join("%.6e" % x for x in d["lsres"])))
KEYS = ["UUU", "UUB", "UBU", "UBB", "BBU", "BBB"]
jump = json.load(open(D + "thirdD_chi0.8000_b-50_N40_th12_chi0.8000_n00_bt-50_Nt24_Nl32_scri_both_ascri.json"))
for F in ("fillD", "fillE"):
    nat = json.load(open(D + "third_chi0.8000_n0_b-50_N30_th12_n6w_m0_n0_chi0.8000_b-50_N24_8_lip-88_u02s_%s.json" % F))
    for L in (2, 3):
        z = 0
        for k in KEYS:
            f = 2 if k[0] != k[1] else 1
            z += f * (complex(*nat["channels"][k][L]) + complex(*jump["channels"][k][L]) / 2)
        print("%s Z%d2 (mean lip) %.16e %.16e" % (F, L, z.real, z.imag))
    for k in KEYS:
        z = complex(*nat["channels"][k][2]); print("%s native %s (2,2) %.16e %.16e" % (F, k, z.real, z.imag))
for k in KEYS:
    z = complex(*jump["channels"][k][2]); print("jump %s (2,2) %.16e %.16e" % (k, z.real, z.imag))
