'Contour admissibility numbers for channel 00c1 (A0^2 conj(A1)): Omega2 = w0 - conj(w1) (m=0 pairs n0 x conj n1),'
import json
import numpy as np

w = {0.0: (0.3736716844180 - 0.0889623156889j, 0.3467109968792 - 0.2739148752912j)}
from pathlib import Path
d = json.loads((Path(__file__).resolve().parents[1] / "data/parents_chi0692.json").read_text(encoding="utf8"))
w[0.692085] = (complex(*d["0"]["w"]), complex(*d["1"]["w"]))

for chi, (w0, w1) in w.items():
    W2 = w0 - np.conj(w1)
    W4 = 2 * w0
    W3 = 2 * w0 - np.conj(w1)
    print("chi=%g  w0=%s  w1=%s" % (chi, np.round(w0, 10), np.round(w1, 10)))
    for name, W in (("Omega2 (m=0)", W2), ("2w0 (m=4)", W4), ("Omega3 (cubic)", W3)):
        a = np.degrees(np.angle(W))
        line = "  %-15s W=%s |W|=%.6f arg=%.4f deg; admissible beta < %.4f;" % (name, np.round(W, 10), abs(W), a, a)
        for beta in (-50, -60, -88, -89, -89.5, -90):
            th = -beta
            s = np.sin(np.radians(a + th))
            line += "  b%g: %+.4f" % (beta, 2 * abs(W) * s)
        print(line)
