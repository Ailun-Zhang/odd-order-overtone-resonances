"""Export the ordered spherical source, contour nodes, adjoint and quadrature weights. Requires the neutral and fourth-harmonic metric arrays."""
import os
import sys
import numpy as np
import modes as M
import metric2d as MD
import third_pole as TP


def fejer1(x):
    """Fejer's first rule on Chebyshev-Gauss nodes x_j (any order) for int_{-1}^{1} F dx."""
    N = len(x)
    th = np.arccos(np.clip(x, -1, 1))
    k = np.arange(1, N // 2 + 1)
    return (2.0 / N) * (1 - 2 * (np.cos(2 * np.outer(th, k)) / (4 * k * k - 1)).sum(axis=1))


def main():
    if len(sys.argv) < 8:
        raise SystemExit("Supply chi, cubic radial/angular sizes, angular truncation, neutral and fourth-harmonic field tags and the output directory.")
    from pathlib import Path
    field_dir = Path(__file__).resolve().parents[1] / "data"
    fields = [field_dir / ("X_" + tag + ext) for tag in sys.argv[5:7] for ext in (".npy", ".json")]
    fields.append(field_dir / ("parents_chi%.4f.json" % float(sys.argv[1])))
    missing = [p.name for p in fields if not p.is_file()]
    if missing:
        raise SystemExit("Metric fields required for source reconstruction: " + ", ".join(missing)
                         + ". For the shipped source, run third_order_kerr/pole_background/residue_functional.py.")
    chi, Nt3, nth3, lmax = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    tag0, tag4, outdir = sys.argv[5], sys.argv[6], sys.argv[7]
    suffix = sys.argv[8] if len(sys.argv) > 8 else ""
    beta = -50.0
    md0 = MD.get_mode(chi, 0)
    W3, m3 = 2 * md0.w - np.conj(md0.w), 2
    x, wq = np.polynomial.legendre.leggauss(nth3)
    th = np.arccos(x)
    geo = TP.geometry(chi, beta, Nt3)
    pa, near = geo[0], geo[1]
    cache = MD.DATA / ("poleQ_chi%.4f_N%d_th%d_%s_U%.3f.npz" % (chi, Nt3, nth3, tag0, geo[-1]["ULO"]))
    Q, tnode = TP.node_values(chi, beta, Nt3, nth3, tag0, tag4, geo[6], th, cache)
    srcs = TP.sources(chi, W3, m3, geo, Q, th, wq, lmax)
    LX = int(os.environ.get("MIXED_EXPORT_L", "2"))   # spheroidal l of the exported component (2 = the one with the (2,2,n) poles)
    A2, cL, G = srcs[LX]
    g2 = (TP.MULT[:, None] * G).sum(axis=0)
    c2 = cL[0]
    Aop = pa.operator(M.leaver_c(W3, chi, -2, m3, A2))
    e1 = TP.e1_row(pa)
    a = np.linalg.solve(Aop.T, e1)
    f2 = a @ g2
    f2b = e1 @ np.linalg.solve(Aop, g2)
    ZW = TP.response(pa, e1, chi, m3, srcs, [W3])[0]
    Zfull = (TP.MULT[:, None] * ZW).sum(axis=0)[0]
    wt = fejer1(pa.x) / 2
    fn = os.path.join(outdir, "g%d_chi%s%s.csv" % (LX, ("%.4f" % chi).rstrip("0").rstrip("."), suffix))
    hdr = [
        "# l = %d fixed-g source g%d(u) of the native cubic (spheroidal l, m = 2, s = -2), summed over ordered helicity channels (UUU + UUB + 2 UBU + 2 UBB + BBU + BBB);" % (LX, LX),
        "#   exactly the vector entering f_%d (mixed third_pole.py; the source definition); only l = 2 carries the (2,2,n) poles." % LX,
        "# chi = %.6f ; fields %s / %s ; Nt3 = %d ; nth3 = %d ; node pass %.0f s" % (chi, tag0, tag4, Nt3, nth3, tnode),
        "# W3 = %.12f %+.12f i ; A_%d(chi W3) = %.12f %+.12f i" % (W3.real, W3.imag, LX, A2.real, A2.imag),
        "# c_%d = b^(%d)_2(chi W3)/(4 W3^2) = %.12e %+.12e i  (weight of f_%d(1) in the spherical (2,2) strain Z)" % (LX, LX, c2.real, c2.imag, LX),
        "# g2 = T_2(r)/(Phi(r) P_W3(r)) with T_2 = -4pi <Sigma 2 rho^-4 T_4[T], S_2>/<S_2,S_2>, Phi = Delta u_r^2/(u(1-u)^2),",
        "#   P_W(r) = exp(iWr) ((r-r-)/2)^(1+2iW+i sig) ((r-r+)/2)^(2-i sig), sig = (W r+ - chi)/eps   (M = 1, m = 2, s = -2)",
        "# contour: 1/r = (1/r+)(1-t) exp(i beta t), beta = -50 deg; u = (r-r+)/(r-r-); nodes t_j = (1+x_j)/2, x_j Chebyshev-Gauss",
        "#   cos((2k+1) pi/(2 Nt3)) in increasing order (interior nodes only; t = 0 horizon, t = 1 scri).",
        "# fill_flag = 1: |u| < %.3f, g2 there is the degree-%d Chebyshev fit (in t) to %d points with |u| from %.3f to %.3f (fill D)." % (
            geo[-1]["UCUT"], geo[-1]["ndeg"], geo[-1]["naux"], geo[-1]["ULO"], geo[-1]["UHI"]),
        "# quadrature: w_t = Fejer first-rule weights for int_0^1 F(t) dt at these nodes (sum w_t = %.15f); for int F du use w_t du/dt." % wt.sum(),
        "# discrete Green function: a = A(W3)^-T e1 (A = collocation matrix of L_u(W3), e1 = barycentric evaluation at t = 1), so",
        "#   f_%d(1; W3) = sum_j a_j g%d_j = %.12e %+.12e i   (direct solve: %.12e %+.12e i)" % (LX, LX, f2.real, f2.imag, f2b.real, f2b.imag),
        "#   l = %d contribution to Z: c_%d f_%d(1; W3) = %.10f %+.10f i ; full native Z(W3) (l = 2..%d) = %.10f %+.10f i" % (LX, LX, LX,
            (c2 * f2).real, (c2 * f2).imag, lmax, Zfull.real, Zfull.imag),
        "# a continuum Green function G(1,u) of L_u(W3) (f(1) = int_0^1 G(1,u) g(u) du along the contour) should satisfy a_j ~ G(1,u_j) w_t,j (du/dt)_j",
        "t,Re_u,Im_u,Re_r,Im_r,Re_g%d,Im_g%d,fill_flag,w_t,Re_dudt,Im_dudt,Re_a,Im_a" % (LX, LX),
    ]
    with open(fn, "w") as fo:
        fo.write("\n".join(hdr) + "\n")
        for j in range(pa.t.size):
            fo.write("%.15f,%.15e,%.15e,%.15e,%.15e,%.15e,%.15e,%d,%.15e,%.15e,%.15e,%.15e,%.15e\n" % (
                pa.t[j], pa.u[j].real, pa.u[j].imag, pa.r[j].real, pa.r[j].imag, g2[j].real, g2[j].imag, int(near[j]), wt[j],
                pa.ut[j].real, pa.ut[j].imag, a[j].real, a[j].imag))
    print("written %s ; f_2(1;W3) sum a g2 vs solve: %.1e ; c_2 f_2 = %s ; Z = %s" % (fn, abs(f2 - f2b), np.round(c2 * f2, 8), np.round(Zfull, 8)), flush=True)


if __name__ == "__main__":
    main()
