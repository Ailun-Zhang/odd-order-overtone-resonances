"Linearized-Einstein residual of the scoping parents at test points: |G'[x]| / |G'-terms| (vacuum check), showing where\nthe Leaver series (|u| < 1 <=> Re r > (r+ + r-)/2 = 1) is valid."
import numpy as np
import third as T3
from common import CHI, parents, coeff_array
rp = 1 + np.sqrt(1 - CHI ** 2)
pts = [6.0 * np.exp(1j * np.radians(88)), 2.2 * np.exp(1j * np.radians(50))]
for beta, t in [(-88, 0.5), (-88, 0.8), (-88, 0.95), (-50, 0.5), (-50, 0.8), (-50, 0.95)]:
    pts.append(rp * np.exp(-1j * np.radians(beta) * t) / (1 - t))
for r0 in pts:
    K, par = parents(CHI, r0, 1.1, N=6, height=True)
    u = (r0 - rp) / (r0 - (1 - np.sqrt(1 - CHI ** 2)))
    res = []
    for k in ("U+", "B+"):
        G1 = coeff_array(T3.einstein1(K, par[k], n=2), 2)
        lin = coeff_array(T3.ricci1(K, par[k], n=2), 2)
        h = coeff_array(par[k][0], 2)
        res.append("%s |G'|=%.1e |h|=%.1e" % (k, np.abs(G1).max(), np.abs(h).max()))
    print("r=%s |u|=%.3f Re r=%.2f: %s" % (np.round(r0, 3), abs(u), r0.real, "  ".join(res)))
