import sympy as sp
t, x, k = sp.symbols('tau x k', real=True)
C1,C2,C3,snp,sp_ = sp.symbols('C1 C2 C3 s_np s_p')
A,B = sp.symbols('A B')
z = x+1
g = sp.Matrix([[-(x**2-1), 1],[1,0]]); coords=[t,x]; gi=g.inv()
Gam = [[[sp.simplify(sum(gi[a,e]*(sp.diff(g[e,b],coords[c])+sp.diff(g[e,c],coords[b])-sp.diff(g[b,c],coords[e])) for e in range(2))/2) for c in range(2)] for b in range(2)] for a in range(2)]
def div(T):
    out=[]
    for b in range(2):
        s=0
        for a in range(2):
            for c in range(2):
                nab = sp.diff(T[a,b],coords[c]) - sum(Gam[e][c][a]*T[e,b] for e in range(2)) - sum(Gam[e][c][b]*T[a,e] for e in range(2))
                s += gi[a,c]*nab
        out.append(sp.simplify(s))
    return out
a1 = C1*z + C2/z + 2*C3; a2 = C2/z**2 + C3/z; a3 = C2/z**3
Tm = sp.exp(-t)*sp.Matrix([[a1,a2],[a2,a3]])
Ttot = Tm + (snp*sp.exp(-t) + sp_*sp.exp(-t)/z)*g
dv = [sp.simplify(q*sp.exp(t)*z**2) for q in div(Ttot)]
print("div T_tot * e^tau z^2:", [sp.expand(q) for q in dv])
cons = sp.solve([sp.Poly(sp.expand(dv[0]),x).coeffs(), sp.Poly(sp.expand(dv[1]),x).coeffs()][0] + sp.Poly(sp.expand(dv[1]),x).coeffs(), [C1,C3,snp,sp_], dict=True)
print("conservation solutions:", cons)
t1 = sp.expand(Ttot[0,0]*sp.exp(t)); t2 = sp.expand(Ttot[0,1]*sp.exp(t)); t3 = sp.expand(Ttot[1,1]*sp.exp(t))
for c in cons:
    T1,T2,T3 = [sp.simplify(q.subs(c)) for q in (t1,t2,t3)]
    Fp = sp.integrate(sp.integrate(-k*T3,x),x) + A + B*x
    e01 = sp.simplify((x**2-1)*sp.diff(Fp,x,2)+(x-1)*sp.diff(Fp,x)-Fp-k*T2)
    W = sp.simplify(z*((x-1)*sp.diff(Fp,x)-Fp))
    dh = sp.simplify(W - k*(T1+(x**2-1)*T2))
    solAB = sp.solve(sp.Poly(sp.numer(sp.together(e01)),x).coeffs(), [A,B], dict=True)
    print("case", c, " (0,1) cond:", solAB, " d/2 =", sp.simplify(dh.subs(solAB[0]) if solAB else dh))
