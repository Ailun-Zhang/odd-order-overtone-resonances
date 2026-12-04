import sympy as sp
t, x, k = sp.symbols('tau x k', real=True)
C1,C2,C3 = sp.symbols('C1 C2 C3')
g = sp.Matrix([[-(x**2-1), 1],[1,0]]); coords=[t,x]; gi=g.inv()
Gam = [[[sp.simplify(sum(gi[a,e]*(sp.diff(g[e,b],coords[c])+sp.diff(g[e,c],coords[b])-sp.diff(g[b,c],coords[e])) for e in range(2))/2) for c in range(2)] for b in range(2)] for a in range(2)]
def div(T):  # nabla^a T_ab
    out=[]
    for b in range(2):
        s=0
        for a in range(2):
            for c in range(2):
                # nabla_c T_ab
                nab = sp.diff(T[a,b],coords[c]) - sum(Gam[e][c][a]*T[e,b] for e in range(2)) - sum(Gam[e][c][b]*T[a,e] for e in range(2))
                s += gi[a,c]*nab
        out.append(sp.simplify(s))
    return out
z = x+1
a1 = C1*z + C2/z + 2*C3; a2 = C2/z**2 + C3/z; a3 = C2/z**3
T = sp.exp(-t)*sp.Matrix([[a1,a2],[a2,a3]])
dv = div(T)
print("div T (primary family):", [sp.factor(sp.simplify(q*sp.exp(t))) for q in dv])
# clock functional: solve F'' = -k t3, (0,1): (x^2-1)F''+(x-1)F'-F = k t2; slope fixed; then d/2 = W - k[t1+(x^2-1)t2]
def clock(t1,t2,t3):
    F = sp.Function('F')
    Fx = sp.integrate(sp.integrate(-k*t3, x), x)
    A,B = sp.symbols('A B')
    Ftot = Fx + A + B*x
    eq01 = sp.simplify((x**2-1)*sp.diff(Ftot,x,2) + (x-1)*sp.diff(Ftot,x) - Ftot - k*t2)
    W = sp.simplify(z*((x-1)*sp.diff(Ftot,x) - Ftot))
    dhalf = sp.simplify(W - k*(t1 + (x**2-1)*t2))
    return sp.simplify(eq01), dhalf, Ftot
for name,(c1,c2,c3) in {'C1':(1,0,0),'C2':(0,1,0),'C3':(0,0,1)}.items():
    sub={C1:c1,C2:c2,C3:c3}
    e01,dh,Ft = clock(a1.subs(sub),a2.subs(sub),a3.subs(sub))
    print(name, " div:", [sp.simplify(q.subs(sub)*sp.exp(t)) for q in dv], "| (0,1) residual:", e01, "| d/2 =", dh)
