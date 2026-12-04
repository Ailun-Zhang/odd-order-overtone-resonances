# clock formula for general neutral weight w (time dependence e^{-w tau}); null-flux check
import sympy as sp
t, x, k, w, d = sp.symbols('tau x k w d')
F = sp.Function('F')(x); t1,t2,t3=[sp.Function(n)(x) for n in ('t1','t2','t3')]
lam=sp.symbols('lam'); coords=[t,x]
def jt_op(Phi,g):
    gi=g.inv()
    Gam=[[[sum(gi[a,e]*(sp.diff(g[e,b],coords[c])+sp.diff(g[e,c],coords[b])-sp.diff(g[b,c],coords[e])) for e in range(2))/2 for c in range(2)] for b in range(2)] for a in range(2)]
    H=sp.Matrix(2,2,lambda a,b: sp.diff(Phi,coords[a],coords[b])-sum(Gam[c][a][b]*sp.diff(Phi,coords[c]) for c in range(2)))
    box=sum(gi[a,b]*H[a,b] for a in range(2) for b in range(2))
    return g*box-H-g*Phi
b=1+lam*d*sp.exp(-w*t); g=sp.Matrix([[-(x**2-b),1],[1,0]])
Phi=x+lam*sp.exp(-w*t)*F
T=lam*sp.exp(-w*t)*sp.Matrix([[t1,t2],[t2,t3]])
E1=(jt_op(Phi,g)-k*T).applyfunc(lambda q: sp.simplify(sp.diff(q,lam).subs(lam,0)*sp.exp(w*t)))
for ij in [(0,0),(0,1),(1,1)]: print(ij, sp.collect(sp.expand(E1[ij]), [d, k]))
