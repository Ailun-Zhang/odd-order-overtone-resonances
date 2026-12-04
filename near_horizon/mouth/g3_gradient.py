# G3: is the gradient energy current G = -(1/2) grad|psi|^2 the H-current of a pure dilaton shift I[f]=(g Box - nn - g) f ?
import sympy as sp
t,x=sp.symbols('tau x',real=True); X=[t,x]; z=x+1
g=sp.Matrix([[-(x**2-1),1],[1,0]]); gi=g.inv()
Gam=[[[sum(gi[a,e]*(sp.diff(g[e,b],X[c])+sp.diff(g[e,c],X[b])-sp.diff(g[b,c],X[e])) for e in range(2))/2 for c in range(2)] for b in range(2)] for a in range(2)]
def hess(f): return sp.Matrix(2,2,lambda a,b: sp.diff(f,X[a],X[b])-sum(Gam[c][a][b]*sp.diff(f,X[c]) for c in range(2)))
def I(f):
    Hs=hess(f); box=sum(gi[a,b]*Hs[a,b] for a in range(2) for b in range(2)); return g*box-Hs-g*f
H=[1,0]; K=[sp.exp(t),-sp.exp(t)*z]
V=sp.exp(-t)/z                                   # |psi|^2 of the primary (unit amplitude), Box V = 0
up=lambda T,Vec: [sp.simplify(sum(gi[m,a]*T[a,b]*Vec[b] for a in range(2) for b in range(2))) for m in range(2)]
Gcur=[sp.simplify(-sp.Rational(1,2)*sum(gi[m,a]*sp.diff(V,X[a]) for a in range(2))) for m in range(2)]
IH=up(I(V),H); IK=up(I(V),K)
print('Box V =',sp.simplify(sum(gi[a,b]*hess(V)[a,b] for a in range(2) for b in range(2))))
print('G (gradient current)  =',Gcur)
print('I[V].H                =',IH)
c=sp.symbols('c'); print('I[V].H - c G, solve c:',sp.solve([sp.simplify(IH[i]-c*Gcur[i]) for i in range(2)],c))
print('I[V].K+ (should have zero x-flux) =',IK)
# flux of G at horizon and mouth (per e^{-tau})
print('G^x at x=1:',sp.simplify(Gcur[1].subs(x,1)*sp.exp(t)),'  G^x at mouth:',sp.limit(Gcur[1]*sp.exp(t),x,sp.oo))
print('G^x = -(1/2) d_tau [ (x+1) V ]_mouth ? ->', sp.simplify(-sp.Rational(1,2)*sp.diff(sp.limit(z*V,x,sp.oo),t)*sp.exp(t)))
