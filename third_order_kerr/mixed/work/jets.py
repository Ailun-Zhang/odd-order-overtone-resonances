"""Truncated bivariate Taylor jets in (dr, dth) with complex coefficients.

A Jet stores c[i, j] = coefficient of dr^i dth^j, kept for i + j <= N.
Derivatives d/dr, d/dth lower the trusted order by one; values are c[0, 0].
"""
import numpy as np

N_DEFAULT = 6


class Jet:
    __array_priority__ = 1000

    def __init__(self, c, N=None):
        c = np.asarray(c, dtype=complex)
        self.N = c.shape[0] - 1 if N is None else N
        self.c = c

    # --- constructors -------------------------------------------------
    @staticmethod
    def const(v, N=N_DEFAULT):
        c = np.zeros((N + 1, N + 1), complex)
        c[0, 0] = v
        return Jet(c, N)

    @staticmethod
    def var(v0, which, N=N_DEFAULT):
        c = np.zeros((N + 1, N + 1), complex)
        c[0, 0] = v0
        if which == 0:
            c[1, 0] = 1.0
        else:
            c[0, 1] = 1.0
        return Jet(c, N)

    @staticmethod
    def from_1d(coeffs, which, N=N_DEFAULT):
        """coeffs[k] = f^(k)(x0)/k! along variable `which`."""
        c = np.zeros((N + 1, N + 1), complex)
        for k in range(min(N + 1, len(coeffs))):
            if which == 0:
                c[k, 0] = coeffs[k]
            else:
                c[0, k] = coeffs[k]
        return Jet(c, N)

    def _mask(self, c):
        N = self.N
        i, j = np.indices(c.shape)
        c[i + j > N] = 0
        return c

    # --- arithmetic ---------------------------------------------------
    def _coerce(self, o):
        if isinstance(o, Jet):
            return o
        return Jet.const(o, self.N)

    def __add__(self, o):
        o = self._coerce(o)
        return Jet(self.c + o.c, self.N)

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.c, self.N)

    def __sub__(self, o):
        o = self._coerce(o)
        return Jet(self.c - o.c, self.N)

    def __rsub__(self, o):
        return self._coerce(o) - self

    def __mul__(self, o):
        if not isinstance(o, Jet):
            return Jet(self.c * o, self.N)
        N = self.N
        a, b = self.c, o.c
        out = np.zeros_like(a)
        for i in range(N + 1):
            for j in range(N + 1 - i):
                if a[i, j] == 0:
                    continue
                out[i:, j:] += a[i, j] * b[: N + 1 - i, : N + 1 - j]
        return Jet(self._mask(out), N)

    __rmul__ = __mul__

    def recip(self):
        N = self.N
        a = self.c
        a0 = a[0, 0]
        b = np.zeros_like(a)
        b[0, 0] = 1.0 / a0
        for d in range(1, N + 1):
            for i in range(d + 1):
                j = d - i
                s = 0j
                for p in range(i + 1):
                    for q in range(j + 1):
                        if p == 0 and q == 0:
                            continue
                        s += a[p, q] * b[i - p, j - q]
                b[i, j] = -s / a0
        return Jet(b, N)

    def __truediv__(self, o):
        if not isinstance(o, Jet):
            return Jet(self.c / o, self.N)
        return self * o.recip()

    def __rtruediv__(self, o):
        return self._coerce(o) * self.recip()

    def __pow__(self, n):
        if isinstance(n, int) and n >= 0:
            out = Jet.const(1.0, self.N)
            base = self
            while n:
                if n & 1:
                    out = out * base
                base = base * base
                n >>= 1
            return out
        if isinstance(n, int):
            return (self ** (-n)).recip()
        return exp(n * log(self))

    def conj(self):
        return Jet(np.conj(self.c), self.N)

    # --- calculus -----------------------------------------------------
    def dr(self):
        N = self.N
        out = np.zeros_like(self.c)
        for i in range(N):
            out[i, :] = (i + 1) * self.c[i + 1, :]
        return Jet(self._mask(out), N)

    def dth(self):
        N = self.N
        out = np.zeros_like(self.c)
        for j in range(N):
            out[:, j] = (j + 1) * self.c[:, j + 1]
        return Jet(self._mask(out), N)

    @property
    def val(self):
        return self.c[0, 0]


def _series_compose(f_coeffs, x):
    """f(x0 + h) with f_coeffs[k] = f^(k)(x0)/k!, h = x - x0 (zero constant term)."""
    h = x - x.val
    out = Jet.const(f_coeffs[0], x.N)
    p = Jet.const(1.0, x.N)
    for k in range(1, x.N + 1):
        p = p * h
        out = out + f_coeffs[k] * p
    return out


def exp(x):
    from math import factorial
    v = np.exp(x.val)
    return _series_compose([v / factorial(k) for k in range(x.N + 1)], x)


def log(x):
    v = x.val
    co = [np.log(v)] + [(-1) ** (k + 1) / (k * v ** k) for k in range(1, x.N + 1)]
    return _series_compose(co, x)


def sin(x):
    from math import factorial
    v = x.val
    d = [np.sin(v), np.cos(v), -np.sin(v), -np.cos(v)]
    return _series_compose([d[k % 4] / factorial(k) for k in range(x.N + 1)], x)


def cos(x):
    from math import factorial
    v = x.val
    d = [np.cos(v), -np.sin(v), -np.cos(v), np.sin(v)]
    return _series_compose([d[k % 4] / factorial(k) for k in range(x.N + 1)], x)


def sqrt(x):
    return x ** 0.5
