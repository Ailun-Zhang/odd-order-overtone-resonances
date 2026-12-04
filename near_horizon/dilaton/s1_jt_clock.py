# S1: JT dilaton equations in thermal chart with clock b=1+d e^{-tau}; which stress drives d?
import sympy as sp
t, x = sp.symbols('tau x', real=True)
d, eps8 = sp.symbols('d k', real=True)   # k = 8 pi G (bookkeeping)
F = sp.Function('F')(x)
G = sp.Function('G')(x)
t1, t2, t3 = [sp.Function(n)(x) for n in ('t1','t2','t3')]
lam = sp.symbols('lam')  # small-parameter tag

def metric(b):
    return sp.Matrix([[-(x**2 - b), 1],[1, 0]])
coords = [t, x]
def christoffel(g):
    gi = g.inv()
    Gam = [[[0]*2 for _ in range(2)] for _ in range(2)]
    for a in range(2):
        for b_ in range(2):
            for c in range(2):
                Gam[a][b_][c] = sp.simplify(sum(gi[a,e]*(sp.diff(g[e,b_],coords[c])+sp.diff(g[e,c],coords[b_])-sp.diff(g[b_,c],coords[e])) for e in range(2))/2)
    return Gam
def hess(Phi, g, Gam):
    H = sp.zeros(2,2)
    for a in range(2):
        for b_ in range(2):
            H[a,b_] = sp.diff(Phi, coords[a], coords[b_]) - sum(Gam[c][a][b_]*sp.diff(Phi, coords[c]) for c in range(2))
    return H
def jt_op(Phi, g):
    # neutral convention: (g Box - nabla nabla - g) Phi = 8 pi G T
    Gam = christoffel(g); H = hess(Phi, g, Gam); gi = g.inv()
    box = sum(gi[a,b_]*H[a,b_] for a in range(2) for b_ in range(2))
    return sp.simplify(g*box - H - g*Phi)

b = 1 + lam*d*sp.exp(-t)
g = metric(b)
Phi = x + lam*(sp.exp(-t)*F + t*sp.exp(-t)*G)
T = lam*sp.exp(-t)*sp.Matrix([[t1, t2],[t2, t3]])
E = jt_op(Phi, g) - eps8*T
E1 = sp.simplify(sp.diff(E, lam).subs(lam, 0))
print("background check:", sp.simplify(jt_op(x, metric(1))))
for (a,b_) in [(0,0),(0,1),(1,1)]:
    print((a,b_), sp.simplify(sp.expand(E1[a,b_]*sp.exp(t))))
