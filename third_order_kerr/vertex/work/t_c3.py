'T c3.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import importlib.util
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MIXED_DIR = (_RELEASE_ROOT / 'third_order_kerr/mixed') / "work"
sys.path.insert(0, str(MIXED_DIR))
import json
import jets as J
import kerr_np as KN
import parents as PA
import second as SE
import basis2d as B2                       # mixed
import metric2d as MD                      # mixed
spec = importlib.util.spec_from_file_location("tensor_vertex", HERE / "third.py")
T3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(T3)


def carr(T, n=2):
    I = np.array([i for dd in range(n + 1) for i in range(dd, -1, -1)]); Jj = np.array([dd - i for dd in range(n + 1) for i in range(dd, -1, -1)])
    return np.array([[T[a][b].c[I, Jj] for b in range(4)] for a in range(4)])


def lin(*terms):
    c0, T0 = terms[0]
    out = [[T0[a][b] * c0 for b in range(4)] for a in range(4)]
    for c, T in terms[1:]:
        out = [[out[a][b] + T[a][b] * c for b in range(4)] for a in range(4)]
    return out


def partA():
    rng = np.random.default_rng(11)
    d = json.load(open(HERE.parent / "data" / "parents_chi0692.json"))["0"]
    md = PA.Mode(0.692085, complex(*d["w"])); md.cU, md.cB = complex(*d["cU"]), complex(*d["cB"])
    K = KN.Kerr(0.692085, 3.4, 1.1, 6, height=True); Kc = KN.Kerr(0.692085, 3.4, 1.1, 6, conj=True, height=True)
    par = PA.four(md, K, Kc)
    x = [par["U+"], par["B+"], par["U-"]]
    def rnd():
        c = (rng.standard_normal((7, 7)) + 1j * rng.standard_normal((7, 7))) * 0.05
        i, j = np.indices(c.shape); c[i + j > 6] = 0
        h = [[None] * 4 for _ in range(4)]
        for a in range(4):
            for b in range(a, 4):
                h[a][b] = h[b][a] = J.Jet(c * (1 + 0.3 * a - 0.2 * b), 6)
        return h
    h23, h13, h12 = rnd(), rnd(), rnd()
    W = [f[1] for f in x]; m = [f[2] for f in x]
    S1 = carr(T3.channel_source(K, *x, (h23, W[1] + W[2], m[1] + m[2]), (h13, W[0] + W[2], m[0] + m[2]),
                                (h12, W[0] + W[1], m[0] + m[1]), n=2))
    S2 = carr(lin((-2, T3.einstein2(K, x[0], (h23, W[1] + W[2], m[1] + m[2]), n=2)),
                  (-2, T3.einstein2(K, x[1], (h13, W[0] + W[2], m[0] + m[2]), n=2)),
                  (-2, T3.einstein2(K, x[2], (h12, W[0] + W[1], m[0] + m[1]), n=2)),
                  (-3, T3.einstein3(K, *x, n=2))))
    print("A: channel_source vs separate calls (random non-vacuum h~, jets to order 2): rel diff %.1e" % (np.abs(S1 - S2).max() / np.abs(S2).max()))


def load(tag):
    meta = json.load(open(MIXED_DIR.parent / "data" / ("X_%s.json" % tag)))
    X = np.load(MIXED_DIR.parent / "data" / ("X_%s.npy" % tag))
    bs = B2.Basis(meta["chi"], meta["beta"], complex(*meta["W"]), meta["m"], meta["Nt"], meta["Nth"], tuple(meta["q"]),
                  spin=meta["spin"], ph=meta["ph"])
    bs.cset = meta["cset"]
    return bs, X, meta


def partB():
    bs0, X0, m0 = load("n6_m0_n0_chi0.0000_b-88_N40_10")
    bs4, X4, m4 = load("n6_m4_n0_chi0.0000_b-88_N24_10")
    md0 = MD.get_mode(0.0, 0)
    print("B: chi=0, beta_R=-88, mixed fields m0 N40x10 (lsres %s), m4 N24x10 (lsres %s)" %
          (["%.0e" % v for v in m0["lsres"]], ["%.0e" % v for v in m4["lsres"]]))
    CH = [("B+", "B+", "U-"), ("U+", "B+", "U-"), ("U+", "U+", "U-"), ("U+", "U+", "B-")]
    for t, th0 in [(0.3, 0.8), (0.5, 1.3), (0.7, 2.2), (0.85, 1.0)]:
        r0 = 2.0 * np.exp(1j * np.radians(88) * t) / (1 - t)
        N = 6
        K = KN.Kerr(0.0, r0, th0, N, height=True); Kc = KN.Kerr(0.0, r0, th0, N, conj=True, height=True)
        par = PA.four(md0, K, Kc)
        h2 = {}
        for bs, X, meta in ((bs0, X0, m0), (bs4, X4, m4)):
            for ip, (p, q) in enumerate(meta["pairs"]):
                Kh, hj = MD.field_jets(bs, X[:, ip], r0, th0, N)
                h2[(p, q)] = h2[(q, p)] = (hj, bs.W, bs.m)
        # pointwise second-order residual of each needed pair: |G'[h~] + G''[x,y]| / |G''|
        rs = {}
        for pq in [("B+", "U-"), ("U+", "U-"), ("U+", "B-"), ("U+", "U+"), ("U+", "B+"), ("B+", "B+")]:
            A = carr(T3.einstein1(K, h2[pq], n=2), 1); B = carr(T3.einstein2(K, par[pq[0]], par[pq[1]], n=2), 1)
            rs[pq] = np.abs(A + B).max() / np.abs(B).max()
        out = []
        for ch in CH:
            x = [par[c] for c in ch]
            W3, m3 = sum(f[1] for f in x), sum(f[2] for f in x)
            G3 = T3.einstein3(K, *x, n=2)
            E = [T3.einstein2(K, x[0], h2[(ch[1], ch[2])], n=2), T3.einstein2(K, x[1], h2[(ch[0], ch[2])], n=2),
                 T3.einstein2(K, x[2], h2[(ch[0], ch[1])], n=2)]
            dG3 = SE.divergence(K, G3, W3, m3)
            dE = [SE.divergence(K, e, W3, m3) for e in E]
            terms = [-3 * dG3] + [-2 * v for v in dE]
            tot = sum(terms)
            scale = max(np.abs(v).max() for v in terms)
            wrong = np.abs(tot - 3 * dG3).max() / scale           # with -6 G''' instead of -3 G'''
            Sj = lin((-3, G3), (-2, E[0]), (-2, E[1]), (-2, E[2]))
            DS = np.abs(KN.vals(K.cov1(Sj, W3, m3))).max()          # natural scale |D S|
            out.append("%s%s%s %.1e [x6: %.1e] |Div S|/|DS| %.1e" % (*ch, np.abs(tot).max() / scale, wrong, np.abs(tot).max() / DS))
        print("   t=%.2f r=%s th=%.1f | Div0 S / max term: %s | 2nd-order residuals: %s" % (
            t, np.round(r0, 2), th0, "  ".join(out), " ".join("%s%s %.0e" % (p, q, v) for (p, q), v in rs.items())), flush=True)


if __name__ == "__main__":
    if "A" in sys.argv[1:]:
        partA()
    partB()
