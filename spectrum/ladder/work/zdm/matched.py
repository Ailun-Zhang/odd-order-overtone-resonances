"""Leading near-extremal Kerr connection, M=1, epsilon=sqrt(1-chi**2).

The rescaled frequency shift b is measured in sqrt((1-chi)/2), equal
to epsilon/2 at leading order. All powers use a real positive base.
"""
from mpmath import mp


def shifts(spin, delta, indices=(0, 1), m=2, s=-2):
    i = mp.j
    x = 1 - spin
    coefficient = mp.exp(-mp.pi*delta) * m ** (-2*i*delta) * (8*x) ** (-i*delta)
    coefficient *= (mp.gamma(2*i*delta) / mp.gamma(-2*i*delta))**2
    for sign in (-1, 1):
        z = mp.mpf('0.5') + sign*s - i*m
        coefficient *= mp.gamma(z - i*delta) / mp.gamma(z + i*delta)
    first, full = [], []
    for n in indices:
        b0 = i * (-1)**n * coefficient * mp.rgamma(-n + 2*i*delta) / mp.factorial(n)
        # Multiply the matched equation by 1/Gamma(-n-i*b) to remove its pole.
        def residual(b):
            return coefficient * mp.rgamma(-n + i*(2*delta-b)) - mp.rgamma(-n - i*b)
        b = mp.findroot(residual, (b0, 1.001*b0), tol=mp.mpf(10)**(5-mp.dps))
        first.append(b0)
        full.append(b)
    return first, full


def cubic(pair):
    b0, b1 = pair
    return 2*b0 - mp.conj(b0) - b1
