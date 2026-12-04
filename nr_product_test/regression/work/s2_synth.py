"""Test the bias and scatter of cubic estimators with synthetic injections on measured strain harmonics.

The regression is linear in the data, Z_est = w . y.  For data  y = (model columns, any coefficients) + Z h22^3 + extras,
Z_est - Z = sum_k coeff_k (w . extra_k).  Extras (built on the REAL parents of the simulation):
  linear modes beyond the fitted depth: (6,6,n > N6), (7,6,1), (7,6,2), (8,6,0)
  products with other linear parents:   ad = h22 d(t), bc = b(t) c(t), aab = h22^2 b(t)   (+ shape errors of d, b)
  overtone dependence of couplings:     quadratic pairs (2,2,n)x(4,4,n'): q10, q01, q11, q20; cubic z001, z011, z002, z111, z012
  higher order:                         f5 = |h22|^2 h22^3, f4 = |h22|^2 h22 c            (response per unit coefficient)
  numerical noise:                      (variant - primary) of the real h66 (lower resolution; second worldtube radius)
Random truths: natural-size couplings with random phases (see DRAW below).  Output: per estimator configuration the rms and
mean of (Z_est - Z)/Z at each t0 and for window means, the per-component rms contributions, the fifth-order response, and
for the free-quadratic comparison the bias at the first crest of |Z_est|(t0).
Usage: python -B s2_synth.py <sim> [ndraw]
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403

name = sys.argv[1]; ND = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
rng = np.random.default_rng(20261203)
S = Sim(name); P = Parents(S); Zt = z66_theory(S.chi)
h22, h44, h66 = S.h(2, 2), S.h(4, 4), S.h(6, 6)
c_lin = h44 - P.drv_ot
# linear (4,4,n) amplitudes and the real-data base fit (sizes only)
C, _ = lsq(c_lin, S.mask(8, 90), [S.e((4, 4, n)) for n in range(5)] + [S.e((5, 4, 0))])
cb, _ = fit66(S, P, 10, 3, "base")
Q0 = cb[-2]; L6 = cb[:4]; L760 = cb[4]
print(f"== {name} chi_f {S.chi:.4f}: real-data sizes (base fit N6 = 3, t0 = 10): |(6,6,n)| = " + ", ".join(f"{abs(x):.2e}" for x in L6)
      + f"; |(7,6,0)| = {abs(L760):.2e}; Q = {fmt(Q0)}; |C44_n| = " + ", ".join(f"{abs(x):.3f}" for x in C[:3]))
e = S.e; A = P.A
EX = {
    "lin664": e((6, 6, 4)), "lin665": e((6, 6, 5)), "lin666": e((6, 6, 6)), "lin667": e((6, 6, 7)),
    "lin761": e((7, 6, 1)), "lin762": e((7, 6, 2)), "lin860": e((8, 6, 0)),
    "ad": h22 * P.d, "ad_shape": h22 * P.D[1] * e((5, 4, 1)), "bc": P.b * c_lin, "bc_shape": P.B[1] * e((3, 2, 1)) * c_lin,
    "aab": h22 ** 2 * P.b, "aab_shape": h22 ** 2 * P.B[1] * e((3, 2, 1)),
    "q10": A[1] * e((2, 2, 1)) * C[0] * e((4, 4, 0)), "q01": A[0] * e((2, 2, 0)) * C[1] * e((4, 4, 1)),
    "q11": A[1] * e((2, 2, 1)) * C[1] * e((4, 4, 1)), "q20": A[2] * e((2, 2, 2)) * C[0] * e((4, 4, 0)),
    "z001": 3 * A[0] ** 2 * A[1] * e((2, 2, 0)) ** 2 * e((2, 2, 1)), "z011": 3 * A[0] * A[1] ** 2 * e((2, 2, 0)) * e((2, 2, 1)) ** 2,
    "z002": 3 * A[0] ** 2 * A[2] * e((2, 2, 0)) ** 2 * e((2, 2, 2)), "z111": A[1] ** 3 * e((2, 2, 1)) ** 3,
    "z012": 6 * A[0] * A[1] * A[2] * e((2, 2, 0)) * e((2, 2, 1)) * e((2, 2, 2)),
    "f5": abs(h22) ** 2 * h22 ** 3, "f4": abs(h22) ** 2 * h22 * c_lin,
}
for i in (0, 1):
    V = Sim(name, variant=i)
    EX[f"noise{i}"] = np.interp(S.t, V.t, V.h(6, 6).real) + 1j * np.interp(S.t, V.t, V.h(6, 6).imag) - h66
KEYS_EX = list(EX)
e1 = eps001(S.chi); e1 = e1 if e1 is not None else (Z66_001_TH[0.692085] / (3 * Z66_000[0.692085]) - 1)


from qnm_leaver import mixing
c8, _ = lsq(S.h(8, 6), S.mask(30, 90), [S.e((8, 6, 0)), S.e((7, 6, 0)), S.e((6, 6, 0)), S.one])
L860 = abs(c8[0] * mixing(8, 6, 0, S.chi, S.W[(8, 6, 0)])[6])
print(f"   realistic sizes: (8,6,0) copy in h66 {L860:.1e}; (7,6,1) = 10 x (7,6,0) x U(0.3,3); nuisance couplings Q_ad, Q_bc, Z_aab = 0.1 x U(0.3,3), random phases")


def draw():
    """One random truth: dict component -> complex coefficient (realistic sizes, random phases)."""
    ph = lambda: np.exp(2j * np.pi * rng.random()); U = lambda a, b: a + (b - a) * rng.random()
    cg = lambda s: s * (rng.normal() + 1j * rng.normal()) / np.sqrt(2)
    g = U(0.5, 2.0); d = {}
    for n in (4, 5, 6, 7):
        d[f"lin66{n}"] = abs(L6[3]) * g ** (n - 3) * ph()
    d["lin761"] = abs(L760) * 10 * U(0.3, 3) * ph(); d["lin762"] = abs(L760) * 40 * U(0.3, 3) * ph(); d["lin860"] = L860 * U(0.5, 2) * ph()
    qad = 0.1 * U(0.3, 3) * ph(); qbc = 0.1 * U(0.3, 3) * ph(); zab = 0.1 * U(0.3, 3) * ph()
    d["ad"] = qad; d["ad_shape"] = qad * U(-0.5, 0.5); d["bc"] = qbc; d["bc_shape"] = qbc * U(-0.5, 0.5)
    d["aab"] = zab; d["aab_shape"] = zab * U(-0.5, 0.5)
    for k in ("q10", "q01", "q11", "q20"):
        d[k] = Q0 * cg(0.03)
    d["z001"] = 0.0; d["z011"] = Zt * cg(0.05); d["z002"] = Zt * cg(0.05); d["z111"] = Zt * cg(0.08); d["z012"] = Zt * cg(0.08)
    return d


T0 = list(range(4, 31, 2))
CONF = [("base", 3, "th"), ("base", 4, "th"), ("ot3", 4, "ot"), ("ot3", 5, "ot"), ("ad+ot3", 3, "ot"), ("ad+ot3", 4, "ot"), ("ad+ot3", 5, "ot"),
        ("ad+ot3+l860", 4, "ot"), ("ad+ot3+l860", 5, "ot"), ("ad+aab+ot3", 4, "ot"), ("ad+aab+ot3", 5, "ot"), ("ad+bc+aab+ot3", 4, "ot")]
RESP = {}
for (model, N6, r44) in CONF:
    R = np.zeros((len(T0), len(KEYS_EX)), complex); cond = []
    for i, t0 in enumerate(T0):
        w, msk, cn = zrow(S, P, t0, N6, model, r44=r44); cond.append(cn)
        for j, k in enumerate(KEYS_EX):
            R[i, j] = w @ EX[k][msk]
    RESP[(model, N6, r44)] = R
    if (model, N6) in (("ad+ot3", 4), ("ad+ot3", 5)):
        print(f"   responses (Z_est shift per unit coefficient)/|Z| for {model}, N6 = {N6} at t0 = 10, 14, 18, 22:")
        for j, k in enumerate(KEYS_EX):
            print(f"      {k:10s} " + "  ".join(f"{abs(R[T0.index(x), j])/abs(Zt):9.3g}@{np.degrees(np.angle(R[T0.index(x), j]/Zt)):+5.0f}" for x in (10, 14, 18, 22)))
    print(f"   cond({model}, N6={N6}) at t0 = 10, 14, 18, 22: " + ", ".join(f"{cond[T0.index(x)]:.1e}" for x in (10, 14, 18, 22)))

draws = [draw() for _ in range(ND)]
Cmat = np.array([[d.get(k, 0.0) for k in KEYS_EX] for d in draws])          # ND x K
print(f"\n   {ND} random truths: (Z_est - Z)/Z   rms %  [mean modulus-bias %]  at t0 = 8 10 12 14 16 18 20 22 24 | window means: 8-12, 8-14, 10-14, 10-16, 12-18, 14-20")
WINS = [(8, 12), (8, 14), (10, 14), (10, 16), (12, 18), (14, 20)]
for conf in CONF:
    B = Cmat @ RESP[conf].T / Zt                                           # ND x len(T0)
    row = " ".join(f"{100*np.sqrt(np.mean(abs(B[:, T0.index(x)])**2)):5.1f}" for x in (8, 10, 12, 14, 16, 18, 20, 22, 24))
    wm = []
    for (a, b) in WINS:
        idx = [T0.index(x) for x in range(a, b + 1, 2)]; bw = B[:, idx].mean(axis=1)
        wm.append(f"{100*np.sqrt(np.mean(abs(bw)**2)):4.1f}[{100*np.mean(bw.real):+4.1f}]")
    print(f"   {conf[0]:20s} N6={conf[1]}: {row} | " + " ".join(wm))
# per-component rms contribution for two configurations, window 12-18
for conf in (("base", 3, "th"), ("ad+ot3", 4, "ot"), ("ad+ot3", 5, "ot"), ("ad+aab+ot3", 4, "ot")):
    idx = [T0.index(x) for x in range(8, 15, 2)]; rbar = RESP[conf][idx].mean(axis=0) / Zt
    contrib = np.sqrt(np.mean(abs(Cmat * rbar[None, :]) ** 2, axis=0)) * 100
    print(f"   per-component rms % (window 8-14) {conf[0]} N6={conf[1]}: " + " ".join(f"{k}:{v:.2f}" for k, v in zip(KEYS_EX, contrib) if v >= 0.05)
          + f" | per unit zeta (f5): {abs(RESP[conf][idx].mean(axis=0)[KEYS_EX.index('f5')]):.3f}, noise1: {100*abs(rbar[KEYS_EX.index('noise1')]):.2f}%")
# crest rule for the unchanged estimator: first local maximum of |Z_est|(t0) for t0 >= 8
B = 1 + Cmat @ RESP[("base", 3, "th")].T / Zt
crest = []
for r in abs(B):
    i = next((i for i in range(T0.index(8), len(T0) - 1) if r[i] >= r[i - 1] and r[i] >= r[i + 1]), None)
    if i is not None:
        crest.append(r[i])
crest = np.array(crest)
print(f"   unchanged estimator, crest rule (first local maximum of |Z_est| at t0 >= 8): found in {len(crest)}/{ND} truths; |Z_est|/|Z| at the crest: mean {crest.mean():.3f}, median {np.median(crest):.3f}, 16-84% {np.percentile(crest,16):.3f}-{np.percentile(crest,84):.3f}; fraction above 1: {np.mean(crest>1):.2f}")

# Mean of six ad+aab+ot3 fits: N6 = 4 at t0 = 10, 12, 14 and N6 = 5 at t0 = 8, 10, 12.
rf = np.concatenate([RESP[("ad+aab+ot3", 4, "ot")][[T0.index(x) for x in (10, 12, 14)]], RESP[("ad+aab+ot3", 5, "ot")][[T0.index(x) for x in (8, 10, 12)]]])
Bf = Cmat @ rf.T / Zt; bm = Bf.mean(axis=1)
contrib = np.sqrt(np.mean(abs(Cmat * (rf.mean(axis=0) / Zt)[None, :]) ** 2, axis=0)) * 100
print(f"\n   Composite (six fits, ad+aab+ot3): rms of (Z_est - Z)/Z = {100*np.sqrt(np.mean(abs(bm)**2)):.2f}% (modulus {100*np.std(bm.real):.2f}%, phase {np.degrees(np.std(bm.imag)):.2f} deg), mean {100*np.mean(bm.real):+.2f}%;"
      f" rms scatter among the six fits {100*np.sqrt(np.mean(np.var(Bf, axis=1))):.2f}%")
print("      per-component rms %: " + " ".join(f"{k}:{v:.2f}" for k, v in zip(KEYS_EX, contrib) if v >= 0.05))
for k in ("f5", "f4", "z001", "z011", "z002", "z012", "z111", "noise0", "noise1", "ad", "bc", "aab"):
    r = rf.mean(axis=0)[KEYS_EX.index(k)]
    print(f"      response of the composite to unit coefficient of {k:6s}: dZ = {r.real:+.4f}{r.imag:+.4f}i   (dZ/Z per unit relative coupling change: {(r/1).real if k.startswith('q') else (r).real:+.4f}{r.imag:+.4f}i)" if k in ("f5", "z001", "z011", "z002", "z012", "z111") else
          f"      response of the composite to unit coefficient of {k:6s}: dZ/|Z| = {abs(r)/abs(Zt):.4g}")
