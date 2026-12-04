# Off-ladder (reflected-branch) neutral principal scalar in JT: does it drive the clock?
import mpmath as mp
mp.mp.dps = 30
delta = mp.mpf('2.05092896617799')
p = mp.mpf(1)/2 - 1j*delta; P = abs(p)**2; mu2 = (p*(p-1)).real
def stress(s, x):
    y = (1-x)/2
    R  = mp.hyp2f1(p, 1-p, 1-s, y)
    Rp = -mp.mpf(1)/2 * mp.diff(lambda yy: mp.hyp2f1(p,1-p,1-s,yy), y)
    L = -2*mp.re(mp.conj(s)*mp.conj(R)*Rp) + (x**2-1)*abs(Rp)**2 + mu2*abs(R)**2
    t1 = 2*abs(s)**2*abs(R)**2 + (x**2-1)*L
    t2 = -2*mp.re(mp.conj(s)*mp.conj(R)*Rp) - L
    t3 = 2*abs(Rp)**2
    return t1, t2, t3
def clock(s, k=1):
    w = 2*mp.re(s)
    # smooth F: F(w)=-k S(w), F'' = -k t3, slope fixed -> F'(w) = k int_w^inf t3
    t3f = lambda xx: stress(s, xx)[2]
    S = lambda xx: (lambda t: t[1] + (xx**2-1)*t[2])(stress(s, xx))
    xw = max(w, mp.mpf(1))
    Cslope = k*mp.quad(t3f, [w, 2*w, 10, 100, mp.inf])
    Fw = -k*S(w)
    def F(xx):  return Fw + Cslope*(xx-w) - k*mp.quad(lambda u: (xx-u)*t3f(u), [w, xx])
    def Fp(xx): return Cslope - k*mp.quad(t3f, [w, xx])
    out = []
    for xx in [mp.mpf('1.0'), mp.mpf('3'), mp.mpf('20')]:
        t1,t2,t3 = stress(s, xx)
        out.append(2*((xx**2-1)*Fp(xx) - (xx+w)*F(xx) - (k/w)*(t1 + (xx**2-1)*t2)))
    t1h,t2h,_ = stress(s, mp.mpf(1))
    return w, out, (2*k*(2*t2h - t1h) if abs(w-1)<mp.mpf('1e-20') else None)
for ds in [0, 1e-3j, -1e-3j, 1e-3, -1e-3, 1e-3+1e-3j]:
    s = p + ds
    w, ds_vals, dh = clock(s)
    print("Ds=",ds," w=",mp.nstr(w,8)," d(x=1,3,20)=",[mp.nstr(v,10) for v in ds_vals]," horizon formula:", mp.nstr(dh,10) if dh is not None else '-')
print("prediction for Ds=i b (w=1): d = 8 k delta b |R(1)|^2 =", mp.nstr(8*delta*1e-3,10))
