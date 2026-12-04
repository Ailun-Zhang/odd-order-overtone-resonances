# G1: off-ladder clock in the charged JT model (e=m=2, delta of grav 22), reusing effective/s1g conventions.
# Check decomposition  d = -2k Phi_+^H + eta [2k(t1+t2)(1) + 4k int_1^inf t3]_primary,  eta = w-1,
# with  -2k Phi_+^H = 2k(2 t2 - t1)(1)  for the full (off-ladder) source incl. Maxwell trace.
import mpmath as mp
mp.mp.dps = 30
delta = mp.mpf('2.05092896617799'); e = mp.mpf(2)
p = mp.mpf(1)/2 - 1j*delta; P = abs(p)**2; mu2 = e**2 - P
nu0 = e - 1j*p
A_ = 1 - p - 1j*e; B_ = p - 1j*e
def RR(nu, x):
    c = 1 - 1j*nu; y = (1-x)/2
    R = mp.hyp2f1(A_, B_, c, y)
    Ry = mp.diff(lambda yy: mp.hyp2f1(A_, B_, c, yy), y)
    return R, -Ry/2
def stress(nu, x):
    s = 1j*nu; w = 2*mp.re(s)
    R, Rp = RR(nu, x)
    sig = -s - 1j*e*(x-1)
    Dsq = 2*mp.re(mp.conj(sig)*mp.conj(R)*Rp) + (x**2-1)*abs(Rp)**2
    L = Dsq + mu2*abs(R)**2
    t1 = 2*abs(sig)**2*abs(R)**2 + (x**2-1)*L
    t2 = 2*mp.re(mp.conj(sig)*mp.conj(R)*Rp) - L
    t3 = 2*abs(Rp)**2
    jx = -2*(mp.im(sig)*abs(R)**2 + (x**2-1)*mp.im(mp.conj(R)*Rp))
    sM = e*jx/w
    return t1 - sM*(x**2-1), t2 + sM, t3, w
def clock_direct(nu, k=1):
    w = stress(nu, mp.mpf(1))[3]
    t3f = lambda xx: stress(nu, xx)[2]
    S = lambda xx: (lambda tt: tt[1] + (xx**2-1)*tt[2])(stress(nu, xx))
    Cslope = k*mp.quad(t3f, [w, 2*w, 10, 100, mp.inf]); Fw = -k*S(w)
    F  = lambda xx: Fw + Cslope*(xx-w) - k*mp.quad(lambda u: (xx-u)*t3f(u), [w, xx])
    Fp = lambda xx: Cslope - k*mp.quad(t3f, [w, xx])
    t1,t2,t3,_ = stress(nu, mp.mpf(3))
    return 2*((9-1)*Fp(3) - (3+w)*F(3) - (k/w)*(t1+8*t2))
def clock_decomp(nu, k=1):
    t1,t2,t3,w = stress(nu, mp.mpf(1))
    t1p,t2p,t3p,_ = stress(nu0, mp.mpf(1))
    I3 = mp.quad(lambda xx: stress(nu0, xx)[2], [1, 2, 10, 100, mp.inf])
    eta = w - 1
    flux_part = 2*k*(2*t2 - t1)
    prim_part = eta*(2*k*(t1p+t2p) + 4*k*I3)
    return flux_part + prim_part, flux_part, prim_part
for dnu in [mp.mpf('1e-4'), mp.mpf('-1e-4'), 1j*mp.mpf('1e-4'), -1j*mp.mpf('1e-4')]:
    dd = clock_direct(nu0+dnu); dc, fp, pp = clock_decomp(nu0+dnu)
    print('dnu=',mp.nstr(dnu,3),' d_direct=',mp.nstr(dd,10),' d_decomp=',mp.nstr(dc,10),' [flux part',mp.nstr(fp,8),', primary part',mp.nstr(pp,8),']')
R1 = RR(nu0, mp.mpf(1))[0]; print('|R(1)|^2 =', mp.nstr(abs(R1)**2, 15))
t1p,t2p,t3p,_ = stress(nu0, mp.mpf(1)); I3 = mp.quad(lambda xx: stress(nu0, xx)[2], [1,2,10,100,mp.inf])
print('primary: t1(1)=',mp.nstr(t1p,12),' t2(1)=',mp.nstr(t2p,12),' int t3=',mp.nstr(I3,12),' 2t2-t1=',mp.nstr(2*t2p-t1p,5))
