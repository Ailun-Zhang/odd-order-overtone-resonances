'Faster evaluation of 2D second-order fields (mixed basis2d/metric2d n6 format) at a node: the contour inversion t(r) and\nthe Chebyshev jets T_i(2t-1) are computed once and shared by all components; angular jets are cached per spin weight.\nfield_jets_all_fast(bs, X, r0, th0, N) == metric2d.field_jets_all (checked to ~1e-14 in t_fastjets).'
import numpy as np
import jets as J
import kerr_np as KN
import opcoef as OC
import modes as M
import metric2d as MD


def _uni(jt, which):
    return jt.c[:, 0].copy() if which == 0 else jt.c[0, :].copy()


def _conv(a, b, N):
    """Truncated product of univariate Taylor coefficient arrays (last axis)."""
    out = np.zeros(np.broadcast_shapes(a.shape[:-1], b.shape[:-1]) + (N + 1,), complex)
    for i in range(N + 1):
        out[..., i:] += a[..., i:i + 1] * b[..., :N + 1 - i]
    return out


def field_jets_all_fast(bs, X, r0, th0, N):
    K = KN.Kerr(bs.chi, r0, th0, N, height=True)
    E = OC.structures(K)
    comps = MD.compset(getattr(bs, "cset", "n6"))[0]
    nc = len(comps)
    rj = J.Jet.var(r0, 0, N)
    tj = J.Jet.var(th0, 1, N)
    x = bs.t_jet(rj) * 2 - 1
    Ts = [J.Jet.const(1.0, N), x]
    for i in range(2, bs.Nt):
        Ts.append(x * Ts[-1] * 2 - Ts[-2])
    Tc = np.array([_uni(T, 0) for T in Ts[:bs.Nt]])            # (Nt, N+1)
    W = bs.W
    lrp, lrm, lr = J.log(rj - bs.rp), J.log(rj - bs.rm), J.log(rj)
    angc = {}
    mask = np.add.outer(np.arange(N + 1), np.arange(N + 1)) > N
    frs, gts = [], []
    for k in range(nc):
        p, q, sig = bs.ph[k], bs.q[k], bs.sig
        P = J.exp((-p - 1j * sig) * lrp + (p + 1j * sig + q + 2j * W) * lrm - 2j * W * lr)
        frs.append(_conv(Tc, _uni(P, 0)[None, :], N))          # (Nt, N+1)
        s = bs.spin[k]
        key = (s, tuple(bs.js[k]))
        if key not in angc:
            angc[key] = np.array([_uni(M.swsh_jet(s, j, bs.m, tj), 1) for j in bs.js[k]])
        gts.append(angc[key])
    out = []
    for col in range(X.shape[1]):
        Xr = X[:, col].reshape(nc, bs.Nt, bs.Nth)
        h = [[J.Jet.const(0.0, N)] * 4 for _ in range(4)]
        for k in range(nc):
            c = np.einsum('ij,ip,jq->pq', Xr[k], frs[k], gts[k])
            c[mask] = 0
            u = J.Jet(c, N)
            h = [[h[a][b] + E[comps[k]][a][b] * u for b in range(4)] for a in range(4)]
        out.append(h)
    return out
