# 2D check: slope-fixed JT clock from mouth asymptotics alone.
# identity (any x): d/2 = -(k/w)[T^x_tau - w(x+w) T^x_x] + (w^2-1) F'(x);  slope fixed => F'(inf)=0
# => d = -(2k/w) lim_{x->inf} [T^x_tau - w(x+w) T^x_x]  (pure outgoing branch suffices at linear order)
import mpmath as mp
mp.mp.dps = 40
delta = mp.mpf('2.05092896617799')
p = mp.mpf(1)/2 - 1j*delta
def model(e):
    e = mp.mpf(e); P = abs(p)**2; mu2 = e**2 - P
    A_ = 1 - p - 1j*e; B_ = p - 1j*e
    def RR(nu, x, branch):
        c = 1 - 1j*nu; y = (1-x)/2
        if branch == 'full':
            f = lambda yy: mp.hyp2f1(A_, B_, c, yy)
        else:  # pure outgoing branch (-y)^{-B} 2F1(B, B-c+1; B-A+1; 1/y), normalized to (x/2)^{-B} at large x
            f = lambda yy: (-yy)**(-B_)*mp.hyp2f1(B_, B_-c+1, B_-A_+1, 1/yy)
        return f(y), -mp.diff(f, y)/2
    def mixed(nu, x, branch):
        s = 1j*nu; w = 2*mp.re(s)
        R, Rp = RR(nu, x, branch)
        sig = -s - 1j*e*(x-1)
        Dsq = 2*mp.re(mp.conj(sig)*mp.conj(R)*Rp) + (x**2-1)*abs(Rp)**2
        L = Dsq + mu2*abs(R)**2
        t1 = 2*abs(sig)**2*abs(R)**2 + (x**2-1)*L
        t2 = 2*mp.re(mp.conj(sig)*mp.conj(R)*Rp) - L
        t3 = 2*abs(Rp)**2
        jx = -2*(mp.im(sig)*abs(R)**2 + (x**2-1)*mp.im(mp.conj(R)*Rp))
        sM = e*jx/w if e != 0 else 0
        t1, t2 = t1 - sM*(x**2-1), t2 + sM
        Txt = t1 + (x**2-1)*t2          # T^x_tau  (g^{x tau}=1, g^{xx}=x^2-1)
        Txx = t2 + (x**2-1)*t3          # T^x_x
        return Txt, Txx, w
    return RR, mixed
for e in [0, 2]:
    RR, mixed = model(e)
    nu0 = e - 1j*p
    print('--- e =', e)
    for dnu in [mp.mpf('1e-4'), -mp.mpf('1e-4'), 1j*mp.mpf('1e-4'), -1j*mp.mpf('1e-4')]:
        nu = nu0 + dnu
        vals = []
        for x in [mp.mpf(10)**3, mp.mpf(10)**5, mp.mpf(10)**7]:
            Txt, Txx, w = mixed(nu, x, 'pure')
            vals.append(-(2/w)*(Txt - w*(x+w)*Txx))
        print(' dnu=', mp.nstr(dnu,3), ' d_mouth(x=1e3,1e5,1e7)=', [mp.nstr(v,10) for v in vals])
    # gaps closed form for comparison: d = 8 delta k|R(1)|^2 (Re dnu - 2 delta Im dnu)
    print(' closed form per 1e-4: Re:', mp.nstr(8*delta*1e-4,10), ' Im:', mp.nstr(-16*delta**2*1e-4,10))
