'Qnm leaver.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import csv
from pathlib import Path
import numpy as np

S = -2
WORK = Path(__file__).resolve().parent
CACHE = WORK / "qnm"


def _angular_mats(m, lmax):
    l0 = max(abs(S), abs(m)); ell = np.arange(l0, lmax + 1, dtype=float)
    X = np.diag(-S * m / (ell * (ell + 1.0))).astype(complex)
    up = ell[1:]
    k = np.sqrt(((up ** 2 - m ** 2) * (up ** 2 - S ** 2)) / (4 * up ** 2 - 1)) / up
    X += np.diag(k, 1) + np.diag(k, -1)
    return np.diag(ell * (ell + 1) - S * (S + 1)).astype(complex), X, X @ X, l0


_AM = {}


def sep_const(c, l, m, A_prev=None, lmax=None):
    """Leaver's angular separation constant A_lm(c), c = a w; A -> l(l+1) - s(s+1) at c = 0."""
    lmax = lmax or max(l, abs(m)) + 24
    key = (m, lmax)
    if key not in _AM:
        _AM[key] = _angular_mats(m, lmax)
    D, X, X2, l0 = _AM[key]
    ev = np.linalg.eigvals(D - c * c * X2 + 2 * c * S * X)
    target = A_prev if A_prev is not None else l * (l + 1) - S * (S + 1)
    return ev[np.argmin(abs(ev - target))]


def _cf(w, chi, m, A, ninv, N):
    """Leaver's radial continued-fraction residual with inversion index ninv (units 2M = 1 internally)."""
    a = chi / 2.0; om = 2.0 * w; b = np.sqrt(1.0 - 4.0 * a * a)
    x = om / 2.0 - a * m
    c0 = 1 - S - 1j * om - (2j / b) * x
    c1 = -4 + 2j * om * (2 + b) + (4j / b) * x
    c2 = S + 3 - 3j * om - (2j / b) * x
    c3 = om * om * (4 + 2 * b - a * a) - 2 * a * m * om - S - 1 + (2 + b) * 1j * om - A + ((4 * om + 2j) / b) * x
    c4 = S + 1 - 2 * om * om - (2 * S + 3) * 1j * om - ((4 * om + 2j) / b) * x
    n = np.arange(0, N + 1, dtype=float)
    al = n * n + (c0 + 1) * n + c0
    be = -2 * n * n + (c1 + 2) * n + c3
    ga = n * n + (c2 - 3) * n + c4 - c2 + 2
    # tail: backwards from N
    t = 0j
    for i in range(N, ninv, -1):
        t = al[i - 1] * ga[i] / (be[i] - t)
    # head: forwards up to ninv
    h = 0j
    for i in range(0, ninv):
        h = al[i] * ga[i + 1] / (be[i] - h)
    return be[ninv] - h - t


def solve(l, m, n, chi, w0, A0=None, N=None, tol=1e-13, maxit=60):
    """Root of the continued fraction near w0 (secant in the complex plane, angular eigenvalue tracked)."""
    N = N or int(max(600, 250 / max(1e-3, (1 - chi * chi)) ** 0.75))
    A_state = [A0]

    def F(w):
        A = sep_const(chi * w, l, m, A_state[0])
        A_state[0] = A
        return _cf(w, chi, m, A, n, N)
    w1 = w0; f1 = F(w1)
    w2 = w0 * (1 + 1e-5) + 1e-7j; f2 = F(w2)
    for _ in range(maxit):
        if f2 == f1:
            break
        w3 = w2 - f2 * (w2 - w1) / (f2 - f1)
        w1, f1 = w2, f2
        w2, f2 = w3, F(w3)
        if abs(w2 - w1) < tol * max(1.0, abs(w2)):
            break
    else:
        raise RuntimeError(f"no convergence for {(l, m, n)} at chi = {chi}")
    return w2, A_state[0]


# Schwarzschild seeds (M = 1).  l = 2 from the literature table; others from the eikonal guess refined overtone by overtone.
_SCHW2 = [0.373671684 - 0.088962316j, 0.346710997 - 0.273914875j, 0.301053455 - 0.478276983j, 0.251504962 - 0.705148202j,
          0.207514580 - 0.946844891j, 0.169299403 - 1.195608054j, 0.133252340 - 1.447910626j, 0.092822336 - 1.703841172j]
_SEED = {}


def schw(l, n):
    if (l, n) in _SEED:
        return _SEED[(l, n)]
    if l == 2 and n < len(_SCHW2):
        w, _ = solve(2, 2, n, 0.0, _SCHW2[n]); _SEED[(l, n)] = w
        return w
    if n == 0:
        g = ((l + 0.5) - 0.5j) / (3 * np.sqrt(3.0))
    elif n == 1:
        g = schw(l, 0) - 0.19j - 0.012 * 2 / l
    else:
        g = 2 * schw(l, n - 1) - schw(l, n - 2)
    w, _ = solve(l, 2 if l >= 2 else 0, n, 0.0, g)
    _SEED[(l, n)] = w
    return w


def qnm(l, m, n, chi, step=0.02):
    """Continuation from chi = 0 in steps <= step (linear extrapolation of the guess)."""
    w = schw(l, n); A = None
    if chi == 0:
        return w
    k = max(2, int(np.ceil(abs(chi) / step)))
    grid = np.linspace(0.0, chi, k + 1)[1:]
    prev = [w]
    for c in grid:
        g = prev[-1] if len(prev) < 2 else 2 * prev[-1] - prev[-2]
        w, A = solve(l, m, n, float(c), g, A)
        prev.append(w)
    return w


def qnm_table(chi, keys):
    """{(l, m, n): w} at spin chi for the requested keys, cached in work/qnm/qnm_<chi>.csv."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"qnm_{chi:.6f}.csv"
    tab = {}
    if f.exists():
        for r in csv.DictReader(open(f)):
            tab[(int(r["l"]), int(r["m"]), int(r["n"]))] = complex(float(r["Re"]), float(r["Im"]))
    new = [k for k in keys if k not in tab]
    for (l, m, n) in new:
        tab[(l, m, n)] = complex(qnm(l, m, n, chi))
    if new:
        with open(f, "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["l", "m", "n", "Re", "Im"])
            for (l, m, n), w in sorted(tab.items()):
                wr.writerow([l, m, n, repr(w.real), repr(w.imag)])
    return {k: tab[k] for k in keys}


if __name__ == "__main__":
    HARMONIC_CONTENT_DIR = (_RELEASE_ROOT / 'nr_product_test/harmonic_content') / "work"
    worst = 0.0
    for chi in (0.686442, 0.692085, 0.857809):
        ref = {(int(r["l"]), int(r["m"]), int(r["n"])): complex(float(r["Re"]), float(r["Im"])) for r in csv.DictReader(open(HARMONIC_CONTENT_DIR / f"qnm_cache_{chi:.6f}.csv"))}
        mine = qnm_table(chi, sorted(ref))
        d = {k: abs(mine[k] - ref[k]) for k in ref}
        kmax = max(d, key=d.get); worst = max(worst, d[kmax])
        print(f"chi = {chi}: {len(ref)} modes, max |dw| = {d[kmax]:.2e} at {kmax}")
    print("Schwarzschild l = 2..8 seeds, n = 0..3:")
    for l in (2, 3, 4, 5, 6, 7, 8):
        print("  l =", l, "  ".join(f"{schw(l, n):.6f}" for n in range(4)))
    print("worst difference from harmonic_content's cached tables:", f"{worst:.2e}")


def mixing(l, m, n, chi, w=None, lmax=None):
    """Spherical content of the spheroidal harmonic of QNM (l, m, n): {l': coefficient}, normalized to 1 at l' = l
    (coefficients of -2Y_{l'm} in -2S_{lm}(a w_lmn), standard phases)."""
    w = qnm(l, m, n, chi) if w is None else w
    lmax = lmax or max(l, abs(m)) + 24
    D, X, X2, l0 = _angular_mats(m, lmax)
    c = chi * w
    ev, vec = np.linalg.eig(D - c * c * X2 + 2 * c * S * X)
    # follow the eigenvalue from c = 0 in 20 steps
    A = l * (l + 1) - S * (S + 1)
    for cc in np.linspace(0, 1, 21)[1:] * c:
        evs = np.linalg.eigvals(D - cc * cc * X2 + 2 * cc * S * X); A = evs[np.argmin(abs(evs - A))]
    v = vec[:, np.argmin(abs(ev - A))]
    v = v / v[l - l0]
    return {l0 + i: v[i] for i in range(min(len(v), l - l0 + 6))}
