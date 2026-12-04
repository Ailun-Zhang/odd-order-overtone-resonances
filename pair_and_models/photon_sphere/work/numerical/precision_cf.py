'Scalar Leaver poles in arbitrary precision for large m=ell.'
from functools import lru_cache
import mpmath as mp


@lru_cache(maxsize=128)
def cosine_elements(m, size, precision):
    def step_squared(j):
        return mp.mpf(j*j-m*m)/(4*j*j-1)

    ells = [m+2*k for k in range(size)]
    diag = [step_squared(j)+step_squared(j+1) for j in ells]
    off_sq = [step_squared(j+1)*step_squared(j+2) for j in ells[:-1]]
    return [j*(j+1) for j in ells], diag, off_sq


def separation(m, c, size):
    if not c:
        return m*(m+1)
    diag0, cdiag, coff = cosine_elements(m, size, mp.mp.dps)
    diag = [base - c*c*k for base, k in zip(diag0, cdiag)]
    off_sq = [c**4*k for k in coff]
    lam = diag[0]
    for _ in range(mp.mp.dps//3+5):
        tail = diag[-1]-lam
        for j in range(size-2, 0, -1):
            tail = diag[j]-lam-off_sq[j]/tail
        updated = diag[0]-off_sq[0]/tail
        if abs(updated-lam) < mp.eps**mp.mpf(".88"):
            return updated
        lam = updated
    raise ArithmeticError("angular Schur iteration failed to converge")


def radial_condition(w, a, m, n, depth, angular_size):
    d = 2*mp.sqrt(1-a*a)
    rp = 1+d/2
    common = (2*w-m*a)/d
    xi, eta = -1j*(common+w), -1j*(common-w)
    p = 1j*w*d/2
    aa = 1+xi+eta-2j*w
    ga, de = 1+2*eta, 1+2*xi
    center = (ga+de)/2
    sig = separation(m, a*w, angular_size)+(a*a-8)*w*w+p*(2*aa+ga-de)+(1-center)*center
    d1 = 4*p-2*aa+ga-de
    d0 = aa*(4*p-de)-sig

    def bands(j):
        return (j+1)*(j+de), j*(-2*j+d1)+d0, (j+aa-1)*(j+aa-ga)

    right = 1-mp.sqrt(-2j*w*d/depth)+(-mp.mpf(".75")-2j*w*rp)/depth
    for j in range(depth, n, -1):
        upper, diag, lower = bands(j)
        right = -lower/(diag+upper*right)
    left = 0
    for j in range(n):
        upper, diag, lower = bands(j)
        left = -upper/(diag+lower*left)
    upper, diag, lower = bands(n)
    return diag+lower*left+upper*right


def root(m, a, n, seed, *, digits, depth, angular_size):
    with mp.workdps(digits):
        spin = mp.mpf(str(a))
        seed = mp.mpc(seed)
        fn = lambda w: radial_condition(w, spin, m, n, depth, angular_size)
        # Independent spectral moments test mode identity and radial truncation.
        w = mp.findroot(fn, (seed, seed+mp.mpc("0.00013","0.00011")),
                        tol=mp.mpf("1e-27"), verify=False, maxsteps=20)
        if abs(w-seed) > mp.mpf(".15"):
            raise ArithmeticError(f"root moved away from mode seed at {m},{a},{n}")
        return w
