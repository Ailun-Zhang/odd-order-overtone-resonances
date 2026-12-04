"""Independent ordinary horizon Taylor solve of the *inhomogeneous* Zerilli ODE.

This file works in y=1-2/r, uses arbitrary precision, and admits the two
specific polynomial manufactured fields used by the radial test. The closed
finite section imposes a_(depth+1)=0; increase depth to check minimality.
"""

import mpmath as mp


def multipliers(omega, ell=2):
    """Polynomial ODE coefficients in y, constant term first."""
    lam = mp.mpf((ell-1)*(ell+2))/2

    def weight(y):
        return (1+3*(1-y)/(2*lam))**2

    def a(y):
        s = 1-y
        return weight(y)*s**2*y

    def b(y):
        s = 1-y
        return weight(y)*(s*s-2*s*y+4j*omega*(1-2*s*s))

    def c(y):
        s = 1-y
        weighted_potential = (2*(lam+1)+3*s+9*s**2/(2*lam)+9*s**3/(4*lam**2))
        return weight(y)*(8j*omega*s+16*omega**2*(1+s))-weighted_potential

    return [mp.taylor(a, 0, 5), mp.taylor(b, 0, 4), mp.taylor(c, 0, 3)]


def test_source(omega_c, fixture):
    _, b, c = multipliers(omega_c)
    if fixture == "unit":
        return c
    if fixture == "zero":
        # L_c(sigma)=C(1-y)-B with differentiation in y.
        return [a-d-f for a, d, f in zip(c+[0], [0]+c, b)]
    raise ValueError(f"Unknown fixture {fixture}")


def outgoing(omega, forcing, depth):
    """Truncate the five-diagonal horizon series and evaluate sum(a_j) at scri."""
    a, b, c = multipliers(omega)
    rows = []
    values = list(forcing)+[mp.mpc(0)]*(depth+1-len(forcing))
    zero = mp.mpc(0)
    def pick(seq, i):
        return seq[i] if 0 <= i < len(seq) else zero
    for k in range(depth+1):
        # [j=k-3, k-2, k-1, k, k+1].
        row = []
        for delta in range(-3, 2):
            j = k+delta
            row.append(j*(j-1)*pick(a, 2-delta)+j*pick(b, 1-delta)+pick(c, -delta))
        rows.append(row)
    # Backward elimination imposes the zero terminal coefficient. After the
    # last superdiagonal is gone, forward substitution is numerically mild.
    for k in range(depth, 0, -1):
        ratio = rows[k-1][4]/rows[k][3]
        for offset in range(3):
            rows[k-1][offset+1] -= ratio*rows[k][offset]
        values[k-1] -= ratio*values[k]
    coefficients = []
    for k in range(depth+1):
        rhs = values[k]
        for j in range(max(0, k-3), k):
            rhs -= rows[k][j-k+3]*coefficients[j]
        coefficients.append(rhs/rows[k][3])
    return mp.fsum(coefficients)


def extrapolated_residue(omega, forcing, depth):
    """Off-axis two-radius Richardson check; omitted term is O(|q|^4)."""
    q = mp.mpc("0.00008", "0.00006")
    def symmetric(d):
        return d*(outgoing(omega+d, forcing, depth)-outgoing(omega-d, forcing, depth))/2
    full, half = symmetric(q), symmetric(q/2)
    return (4*half-full)/3
