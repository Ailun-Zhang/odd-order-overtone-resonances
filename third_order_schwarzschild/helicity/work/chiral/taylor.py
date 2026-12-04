"""Taylor-series tools for the factored RWZ equation in y=1-2/r: a U''+b U'+c U = den*F, F = force/2."""
import numpy as np
from numpy.polynomial import polynomial as P
X = np.array([1.0, -1.0]); G = np.array([0.0, 0.5, -1.0, 0.5]); BETA = np.array([-1.0, 4.0, -2.0])


def coeffs(L, par, w):
    if par == "odd":
        den = np.array([1.]); pot = P.polyadd(L*(L+1)/2, -1.5*X)
    else:
        lam = (L-1)*(L+2)/2
        den = P.polypow(P.polyadd(lam, 1.5*X), 2)
        pot = P.Polynomial([lam**2*(lam+1), 1.5*lam**2, 2.25*lam, 9/8])(P.Polynomial(X)).coef
    a = P.polymul(den, G)
    b = P.polymul(den, P.polyadd(P.polyder(G), 2j*w*BETA))
    c = P.polysub(P.polymul(den, P.polyadd(4j*w*X, 8*w**2*P.polyadd(1, X))), pot)
    return a, b, c, den


def shift(p, y0):
    """Coefficients of p(y0+eta) in eta."""
    return P.Polynomial(p)(P.Polynomial([y0, 1])).coef


def solve(a, b, c, rhs, U0, U1=None, n=40):
    """Taylor coefficients about the expansion point; rhs = Taylor coeffs of den*F there (len>=n).
    a[0]==0 (regular singular point): U1 must be None and is fixed by the recurrence."""
    a = np.r_[a, np.zeros(4)]; b = np.r_[b, np.zeros(4)]; c = np.r_[c, np.zeros(4)]
    rhs = np.r_[np.asarray(rhs, complex), np.zeros(max(0, n+4-len(rhs)))]
    U = np.zeros(n+2, complex); U[0] = U0
    sing = abs(a[0]) < 1e-14*max(1, abs(a[1]))
    start = 1 if sing else 2
    if not sing:
        U[1] = U1
    for m in range(start, n+1):
        # equation at power k = m-2 (ordinary) or k = m-1 (singular); collect known terms
        k = m-1 if sing else m-2
        s = 0j
        for j in range(0, min(k+3, len(a))):
            for coef, d in ((a, 2), (b, 1), (c, 0)):
                if j >= len(coef):
                    continue
                idx = k-j+d
                if idx < 0 or idx >= m:
                    continue
                fac = 1. if d == 0 else (idx if d == 1 else idx*(idx-1))
                s += coef[j]*fac*U[idx]
        lead = (a[1]*m*(m-1)+b[0]*m) if sing else a[0]*m*(m-1)
        U[m] = (rhs[k]-s)/lead
    return U[:n+1]


def phi_in(L, par, w, n=6000):
    a, b, c, den = coeffs(L, par, w)
    return solve(a, b, c, np.zeros(n+4), 1.0, None, n)


def evaluate(cf, y, d=0):
    return P.polyval(y, P.polyder(cf, d)) if d else P.polyval(y, cf)
