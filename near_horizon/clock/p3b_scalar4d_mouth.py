# P3b: 4D test scalar on NHEK, clock from the 4D mouth formula (P2):
#   -4 pi w eps d_JT = lim Phi_{V_w}[8 pi T],  V_w = d_tau - w(x+w) d_x + (1+w) d_phi.
# psi = e^{-s tau+i m phi}R(x)S(th).  Using the angular equation, I2 + m^2 I3 = K I1 exactly, so
#   Phi_{V_w}/(2 pi I1) = 2P + w(x+w)[L_R + K|R|^2]      (no angular data left)
#   P = Re{[(-s-im(x-1))R+(x^2-1)R'] conj[(-s+(1+w)im)R - w(x+w)R']},
#   L_R = 2Re(-s R conj R') + (x^2-1)|R'|^2 + 2Re(i m (x-1) R' conj R).
import mpmath as mp
mp.mp.dps = 40
m = 2
for delta in [mp.mpf('2.05092896617799'), mp.mpf('1.1'), mp.mpf('0.6')]:
    p = mp.mpf(1)/2 - 1j*delta; K = p*(p-1) + m**2
    Aa = 1 - p - 1j*m; Bb = p - 1j*m; s0 = p + 1j*m
    def Rout(s, x):
        cc = 1 - s; y = (1-x)/2
        f = lambda yy: (-yy)**(-Bb)*mp.hyp2f1(Bb, Bb-cc+1, Bb-Aa+1, 1/yy)
        return f(y), -mp.diff(f, y)/2
    def flux(s, x):
        w = 2*mp.re(s); R, Rp = Rout(s, x)
        a1 = (-s - 1j*m*(x-1))*R + (x**2-1)*Rp
        a2 = (-s + (1+w)*1j*m)*R - w*(x+w)*Rp
        P = mp.re(a1*mp.conj(a2))
        LR = 2*mp.re(-s*R*mp.conj(Rp)) + (x**2-1)*abs(Rp)**2 + 2*mp.re(1j*m*(x-1)*Rp*mp.conj(R))
        return 2*P + w*(x+w)*(LR + mp.re(K)*abs(R)**2), w
    print('=== delta =', mp.nstr(delta, 8))
    for x in [mp.mpf(10)**4, mp.mpf(10)**6]:
        f0, w0 = flux(s0, x)
        res = {}
        for name, dnu in [('re+', mp.mpf('1e-5')), ('re-', -mp.mpf('1e-5')), ('im+', 1j*mp.mpf('1e-5')), ('im-', -1j*mp.mpf('1e-5'))]:
            s = s0 + 1j*dnu; f, w = flux(s, x)
            res[name] = -(2/w)*f          # 2D-normalized clock (k=1): d = -(2/w) lim[...]
        cRe = (res['re+'] - res['re-'])/mp.mpf('2e-5'); cIm = (res['im+'] - res['im-'])/mp.mpf('2e-5')
        print(' x=%s  on-ladder flux=%s  c_Re=%s  c_Im=%s  c_Im/c_Re=%s  -2delta=%s' % (mp.nstr(x,3), mp.nstr(f0,5), mp.nstr(cRe,12), mp.nstr(cIm,12), mp.nstr(cIm/cRe,12), mp.nstr(-2*delta,12)))
