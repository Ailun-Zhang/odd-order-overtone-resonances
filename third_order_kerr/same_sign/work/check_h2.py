'Premise check for the no-contact-term extraction: falloff of a 2D second-order solution (mixed basis2d format, h.n=0\ngauge) at scri.  For basis q_k = -1 the exact O(1/r) coefficient of each Kinnersley component is\nC_k(th) = lim r u_k = sum_j (sum_i c_kij) sY_j(th)   (T_i(1) = 1, r P_k -> 1).\nRequirement (gauge vector to Bondi O(1/r), no log r in h3): C_ll = C_lm = C_lmb = C_mmb = 0, i.e. those components are\nO(r^-2); only the shear-type components mm, mbmb may carry 1/r.  Also prints r^p |u_k| at large r to show the power.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import json
from pathlib import Path
import numpy as np
import jets as J
import modes as M
import basis2d as B2

NAMES = ["ll", "lm", "lmb", "mm", "mbmb", "mmb"]


def load(tag, datadir):
    meta = json.load(open(datadir / ("X_%s.json" % tag)))
    X = np.load(datadir / ("X_%s.npy" % tag))
    bs = B2.Basis(meta["chi"], meta["beta"], complex(*meta["W"]), meta["m"], meta["Nt"], meta["Nth"], tuple(meta["q"]),
                  spin=meta["spin"], ph=meta["ph"])
    return bs, X, meta


def leading(bs, Xc, th):
    nc = len(bs.spin)
    Xr = Xc.reshape(nc, bs.Nt, bs.Nth)
    out = {}
    for k in range(nc):
        Y = np.array([[M.swsh_jet(bs.spin[k], j, bs.m, J.Jet.var(t, 1, 1)).val for j in bs.js[k]] for t in th])  # (nth, Nth)
        out[NAMES[k]] = Y @ Xr[k].sum(axis=0)
    return out


def values(bs, Xc, r0, th):
    nc = len(bs.spin)
    Xr = Xc.reshape(nc, bs.Nt, bs.Nth)
    rj = J.Jet.var(r0, 0, 1)
    out = {}
    for k in range(nc):
        fr = np.array([x.val for x in bs.radial_jets(k, rj)])
        Y = np.array([[M.swsh_jet(bs.spin[k], j, bs.m, J.Jet.var(t, 1, 1)).val for j in bs.js[k]] for t in th])
        out[NAMES[k]] = Y @ (fr @ Xr[k])
    return out


def main():
    tag = sys.argv[1]
    datadir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "data"
    bs, X, meta = load(tag, datadir)
    th = np.linspace(0.15, np.pi - 0.15, 9)
    print("tag %s  chi %g beta %g W %s m %d  pairs %s" % (tag, meta["chi"], meta["beta"], np.round(bs.W, 5), bs.m, meta.get("pairs")))
    for ip in range(X.shape[1]):
        C = leading(bs, X[:, ip], th)
        ref = max(np.max(np.abs(C["mbmb"])), np.max(np.abs(C["mm"])), 1e-300)
        s = "  ".join("%s %.1e" % (k, np.max(np.abs(C[k])) / ref) for k in NAMES)
        pw = []
        for k in NAMES:
            rr = [bs.r_of_t(1 - e) for e in (1e-3, 1e-4)]
            v = [np.max(np.abs(values(bs, X[:, ip], r0, th)[k])) for r0 in rr]
            pw.append("%s %.2f" % (k, np.log(v[0] / v[1]) / np.log(abs(rr[1]) / abs(rr[0])) if v[1] > 0 else np.nan))
        print(" pair %s: |lim r u_k| / |lim r u_shear| : %s" % (meta["pairs"][ip] if "pairs" in meta else ip, s))
        print("        fitted falloff power p (|u| ~ r^-p, |r| 1.7e3 -> 1.7e4): %s" % "  ".join(pw))


if __name__ == "__main__":
    main()
