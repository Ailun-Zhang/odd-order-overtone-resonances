'offset: completion of a partial (non-conserved) cubic source at scri, bondi convention.'
import numpy as np
from numpy.polynomial import polynomial as P
from frozen_source import apply_pencil


def pot_series(n):
    num = np.array([6, 3, 2.25, .5625])
    inv = np.array([(k+1)*(-.75)**k for k in range(n)])
    return P.polymul(num, inv)[:n]


def pencil_laurent(g, jmin, w, n):
    """L on sum_k g[k] sigma^(jmin+k); result indexed by power jmin-1+i, i<n."""
    out = np.zeros(n, complex)
    pot = pot_series(n+2)

    def add(power, val):
        i = power-(jmin-1)
        if 0 <= i < n:
            out[i] += val
    for k, gk in enumerate(g):
        if gk == 0:
            continue
        q = jmin+k
        add(q, gk*q*(q-1)); add(q+1, -gk*q*(q-1))
        add(q, 2*gk*q); add(q+1, -3*gk*q); add(q-1, -4j*w*gk*q); add(q+1, 8j*w*gk*q)
        add(q, 16*w*w*gk); add(q+1, (8j*w+16*w*w)*gk)
        for m, pm in enumerate(pot):
            add(q+m, -pm*gk)
    return out


def outgoing_series(w, order):
    e = np.zeros(order+1, complex)
    e[0] = 1
    for m in range(order):
        lap = pencil_laurent(e[:m+1], 0, w, m+2)   # index i <-> power i-1
        e[m+1] = lap[m+1]/(4j*w*(m+1))
    return e


def log_remainder_laurent(e, w):
    """Single-valued part of L(E log sigma): 2s(1-s)E'+(1-2s)E-4iw(1-2s^2)E/s; index i <-> power i-1."""
    de = P.polyder(e)
    a = P.polymul([0, 2, -2], de)
    b = P.polymul([1, -2], e)
    c = -4j*w*P.polymul([1, 0, -2], e)          # times sigma^-1
    n = max(len(a), len(b), len(c)-1)+1
    out = np.zeros(n+1, complex)
    out[1:1+len(a)] += a
    out[1:1+len(b)] += b
    out[:len(c)] += c
    return out


class Completion:
    def __init__(self, poles, w, order=8):
        """poles[j] = coefficient of sigma^-j for j=1..5 of the regularized partial source."""
        self.w, self.order = w, order
        self.e = outgoing_series(w, order)
        res = {j: poles.get(j, 0j) for j in range(1, 6)}
        self.d = {}
        for n in (3, 2, 1):
            # L(sigma^-n) leads with 4iw n sigma^(-n-1)
            dn = -res[n+1]/(4j*w*n)
            self.d[n] = dn
            lap = pencil_laurent([1.], -n, w, n+1)    # powers -n-1 .. -1
            for i, v in enumerate(lap):
                p = -n-1+i
                if p < 0:
                    res[-p] += dn*v
        rem = log_remainder_laurent(self.e, w)
        self.b = res[1]/(4j*w)
        self.leftover = {j: res[j] for j in (5, 4)}
        lap_pole = -4j*w                                # sigma^-1 coefficient of L(E log s)
        self.residual = res[1]+self.b*lap_pole
        self.rem = rem

    def pole_part(self, s):
        out = np.zeros_like(s, dtype=complex)
        for n, dn in self.d.items():
            lap = pencil_laurent([1.], -n, self.w, n+1)
            for i, v in enumerate(lap):
                out += dn*v*s**(-n-1+i)
        out += self.b*self.rem[0]/s
        return out

    def near(self, s, terms=14):
        """Regular part of L C as a power series (plus the O(s^order) log s term), safe at s=0."""
        w = self.w
        coef = np.zeros(terms, complex)
        for n, dn in self.d.items():
            lap = pencil_laurent([1.], -n, w, n+1+terms)
            coef += dn*lap[n+1:n+1+terms]
        rem = self.rem[1:1+terms]
        coef[:len(rem)] += self.b*rem
        out = P.polyval(s, coef)
        e = self.e
        lin = apply_pencil(s, *(P.polyval(s, P.polyder(e, m)) for m in range(3)), w)
        safe = np.where(s == 0, 1, s)
        out += np.where(s == 0, 0, self.b*np.log(safe)*lin)
        return out

    def source(self, s):
        """L C at complex sigma (full, including the cancelling poles)."""
        w = self.w
        out = np.zeros_like(s, dtype=complex)
        for n, dn in self.d.items():
            g = dn*s**(-n)
            out += apply_pencil(s, g, -n*g/s, n*(n+1)*g/s**2, w)
        e = self.e
        E, dE, ddE = (P.polyval(s, P.polyder(e, m)) for m in range(3))
        lin = apply_pencil(s, E, dE, ddE, w)
        rem = sum(c*s**(i-1) for i, c in enumerate(self.rem))
        out += self.b*(np.log(s)*lin+rem)
        return out
