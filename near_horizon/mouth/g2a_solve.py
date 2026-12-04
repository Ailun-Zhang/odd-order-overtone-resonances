import sympy as sp
exec(open('g2a_killing.py').read().split("sol=sp.dsolve")[0].replace("print((i,j)","pass#"))
c,b0,b1,cc=sp.symbols('c b0 b1 cc')
trial={A:sp.Integer(1),B:b0+b1*x,C:cc}
eqs=[sp.simplify((L[i,j].subs(trial)).doit()) for i in range(4) for j in range(i,4)]
num=[sp.numer(sp.together(sp.expand_trig(e))) for e in eqs if e!=0]
coeffs=[]
for n in num:
    n=sp.expand(n.rewrite(sp.exp))
    coeffs+= sp.Poly(sp.expand(n),x,sp.exp(sp.I*th)).coeffs()
print(sp.solve(coeffs,[b0,b1,cc],dict=True))
