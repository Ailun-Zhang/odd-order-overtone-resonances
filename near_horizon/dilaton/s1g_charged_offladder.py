# Charged (Kerr-like, e=m=2) principal scalar + Gauss-law Maxwell trace in JT: clock vs ladder offset.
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
    jx_over_q = -2*(mp.im(sig)*abs(R)**2 + (x**2-1)*mp.im(mp.conj(R)*Rp))
    sM = e*jx_over_q/w          # Maxwell trace: -E dE/g^2 with dE=-g^2 j^x/w
    # add sM*g_ab : g_tt=-(x^2-1), g_tx=1, g_xx=0
    return t1 - sM*(x**2-1), t2 + sM, t3, w
def clock(nu, k=1):
    w = stress(nu, mp.mpf(1))[3]
    t3f = lambda xx: stress(nu, xx)[2]
    S = lambda xx: (lambda t: t[1] + (xx**2-1)*t[2])(stress(nu, xx))
    Cslope = k*mp.quad(t3f, [w, 2*w, 10, 100, mp.inf]); Fw = -k*S(w)
    F  = lambda xx: Fw + Cslope*(xx-w) - k*mp.quad(lambda u: (xx-u)*t3f(u), [w, xx])
    Fp = lambda xx: Cslope - k*mp.quad(t3f, [w, xx])
    vals=[]
    for xx in [mp.mpf(1), mp.mpf(4), mp.mpf(25)]:
        t1,t2,t3,_ = stress(nu, xx)
        vals.append(2*((xx**2-1)*Fp(xx) - (xx+w)*F(xx) - (k/w)*(t1+(xx**2-1)*t2)))
    t1h,t2h,_,_ = stress(nu, mp.mpf(1))
    return w, vals, F(mp.mpf(1)), t1h, t2h
# residual check of radial equation for primary
R, Rp = RR(nu0, mp.mpf(3)); print("primary R(3) vs (z/2)^-a:", mp.nstr(R,12), mp.nstr((mp.mpf(4)/2)**(-(p-1j*e)),12))
for dnu in [0, 1e-3, -1e-3, 1e-3j, -1e-3j]:
    w, vals, F1, t1h, t2h = clock(nu0 + dnu)
    print("dnu=",dnu," w=",mp.nstr(w,8)," d(x=1,4,25)=",[mp.nstr(v,9) for v in vals]," F(1)=",mp.nstr(F1,9)," t1(1)=",mp.nstr(t1h,9))
