"(b) G'' (third.py) vs scoping second.py einstein2 (vacuum parents) and R'' vs second.ricci2 (random fields), jets to\norder 2; slot symmetry of G'''; Kerr background Ricci; timing."
import time
import numpy as np
import kerr_np as KN
import second as SE
import third as T3
from common import CHI, parents, rand_metric, coeff_array, rel

rng = np.random.default_rng(1)
for chi, (r0, th0) in [(CHI, (3.1, 1.2)), (CHI, (7.5, 2.3)), (0.0, (4.0, 0.9))]:
    K, par = parents(chi, r0, th0, N=6, height=True)
    # G'' for vacuum parent pairs: n = 2 is the exact order (parents exact to order 4)
    for p, q in [("B+", "U-"), ("U+", "B-"), ("U+", "U-"), ("U+", "B+"), ("U+", "U+")]:
        Fp, Fq = SE.Field(K, *par[p]), SE.Field(K, *par[q])
        A = coeff_array(SE.einstein2(K, Fp, Fq), 2)
        B = coeff_array(T3.einstein2(K, par[p], par[q], n=2), 2)
        print("chi=%.6f (%.1f,%.1f) G''[%s,%s]: rel diff (jets to order 2) %.2e   |G''| %.3e"
              % (chi, r0, th0, p, q, rel(A, B), np.abs(A[:, :, 0]).max()))
    # R'' for random non-vacuum fields with random complex W and m, no height
    Kn = KN.Kerr(chi, r0, th0, 6, height=False)
    h1, h2 = rand_metric(Kn, rng), rand_metric(Kn, rng)
    f1, f2 = (h1, 0.41 - 0.13j, 1), (h2, -0.2 - 0.07j, -3)
    A = coeff_array(SE.ricci2(Kn, SE.Field(Kn, *f1), SE.Field(Kn, *f2)), 4)
    B = coeff_array(T3.ricci2(Kn, f1, f2), 4)
    print("   R''[rand,rand] vs second.ricci2: rel diff (jets to order 4) %.2e" % rel(A, B))
    # symmetry of G''' in its slots (parents)
    a, b, c = par["U+"], par["B+"], par["U-"]
    G = [coeff_array(T3.einstein3(K, *perm, n=2), 2) for perm in [(a, b, c), (b, c, a), (c, a, b), (b, a, c), (a, c, b), (c, b, a)]]
    print("   G''' slot symmetry (6 permutations, U+ B+ U-): max rel diff %.2e" % max(rel(G[0], g) for g in G[1:]))

# timing at K.N = 6 (mixed setting)
K, par = parents(CHI, 3.1, 1.2, N=6, height=True)
a, b, c = par["U+"], par["U+"], par["U-"]
for n in (4, 2, 0):
    t0 = time.time()
    for _ in range(10):
        T3.einstein3(K, a, b, c, n=n)
    print("timing einstein3 n=%d: %.1f ms per call" % (n, (time.time() - t0) * 100))
t0 = time.time()
for _ in range(10):
    T3.einstein2(K, a, c, n=2)
print("timing einstein2 n=2: %.1f ms per call" % ((time.time() - t0) * 100))
F1, F2 = SE.Field(K, *a), SE.Field(K, *c)
t0 = time.time(); SE.einstein2(K, F1, F2); print("   (second.py einstein2 incl. Field setup: %.0f ms)" % ((time.time() - t0) * 1e3))
