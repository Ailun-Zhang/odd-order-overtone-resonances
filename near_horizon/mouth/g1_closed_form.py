# G1: closed form of the linear off-ladder clock in the scalar JT models; Kerr normalization; eps^2 K_refl.
import sympy as sp
e,dl,sR,sI=sp.symbols('e delta sR sI',real=True)
# horizon K_+ flux part: d_flux = -4k f(s)|R(1)|^2, f = |s|^2 + mu^2 - 2 e Im s / w, w = 2 Re s, mu^2 = e^2 - 1/4 - delta^2
s=sp.Rational(1,2)+sR+sp.I*(e-dl+sI)     # s = s0 + ds, s0 = 1/2 + i(e-delta)
w=2*sp.re(s); f=sp.Abs(s)**2+e**2-sp.Rational(1,4)-dl**2-2*e*sp.im(s)/w
lin=lambda q: sp.simplify(sp.diff(q,sR).subs({sR:0,sI:0})*sR+sp.diff(q,sI).subs({sR:0,sI:0})*sI)
dflux=lin(-4*f)
# primary part: eta[2(t1+t2)(1) + 4 int t3], t1=2|nu0|^2, t2=|nu0|^2, int t3=|a|^2/2, eta = 2 sR
nu0sq=sp.Rational(1,4)+(e-dl)**2; asq=sp.Rational(1,4)+(e+dl)**2
dprim=2*sR*(2*(3*nu0sq)+4*asq/2)
# ds = i dnu  ->  sR = -Im dnu, sI = Re dnu
nR,nI=sp.symbols('nuR nuI',real=True)
dtot=sp.expand((dflux+dprim).subs({sR:-nI,sI:nR}))  # note: primary part enters with eta=w-1=2 sR and sign as in g1_decomp
print('d_flux  =',sp.factor(dflux.subs({sR:-nI,sI:nR})))
print('d_total =',sp.factor(dtot),'   (k|R(1)|^2 = 1)')
dnum=dtot.subs({e:2,dl:sp.Float('2.05092896617799',20)})
print('numeric (e=2):',sp.N(dnum,10))
