# G2a: NHEK thermal ingoing corotating chart; find K_+ = e^tau(A d_tau + B d_x + C d_phi); verify Killing.
import sympy as sp
t,x,th,ph=sp.symbols('tau x theta phi',real=True)
X=[t,x,th,ph]
Gm=(1+sp.cos(th)**2)/2; Lm=2*sp.sin(th)/(1+sp.cos(th)**2)
g=sp.zeros(4)
g[0,0]=Gm*(-(x**2-1))+Gm*Lm**2*(x-1)**2; g[0,1]=g[1,0]=Gm
g[2,2]=Gm; g[3,3]=Gm*Lm**2; g[0,3]=g[3,0]=Gm*Lm**2*(x-1)
def lie_metric(V):
    return sp.Matrix(4,4,lambda a,b: sum(V[c]*sp.diff(g[a,b],X[c]) + g[c,b]*sp.diff(V[c],X[a]) + g[a,c]*sp.diff(V[c],X[b]) for c in range(4)))
A,B,C=[sp.Function(n)(x) for n in 'ABC']
K=[sp.exp(t)*A,sp.exp(t)*B,0,sp.exp(t)*C]
L=lie_metric(K).applyfunc(lambda e: sp.simplify(e*sp.exp(-t)))
for i in range(4):
    for j in range(i,4):
        if L[i,j]!=0: print((i,j),sp.factor(sp.simplify(L[i,j])))
sol=sp.dsolve([sp.Eq(sp.simplify(L[1,1]),0)],[A]); print(sol)
tr={A:1,B:-(x+1),C:sp.Integer(-1)}
Kp=[sp.exp(t),-sp.exp(t)*(x+1),0,-sp.exp(t)]
for V,name in [([1,0,0,0],'H'),([0,0,0,1],'dphi'),(Kp,'K+')]:
    print(name,'Killing:',lie_metric(V).applyfunc(sp.simplify)==sp.zeros(4))
Hv=[1,0,0,0]
print('[H,K+]=',[sp.simplify(sum(Hv[c]*sp.diff(Kp[a],X[c]) - Kp[c]*sp.diff(Hv[a],X[c]) for c in range(4))) for a in range(4)])
