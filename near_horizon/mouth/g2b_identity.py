# G2b: 4D identity on NHEK: J_+ = (L_K S).H - div(A) - (div J_H) K,  A^{mn} = K^n J_H^m - J_H^n K^m
import sympy as sp
t,x,th,ph=sp.symbols('tau x theta phi',real=True); X=[t,x,th,ph]
Gm=(1+sp.cos(th)**2)/2; Lm=2*sp.sin(th)/(1+sp.cos(th)**2)
g=sp.zeros(4); g[0,0]=Gm*(-(x**2-1))+Gm*Lm**2*(x-1)**2; g[0,1]=g[1,0]=Gm
g[2,2]=Gm; g[3,3]=Gm*Lm**2; g[0,3]=g[3,0]=Gm*Lm**2*(x-1)
gi=sp.simplify(g.inv()); sq=sp.sqrt(sp.factor(-g.det())); sq=sp.simplify(sq)
print('sqrt(-g)=',sq)
K=[sp.exp(t),-sp.exp(t)*(x+1),0,2*sp.exp(t)]; H=[1,0,0,0]
S=sp.Matrix(4,4,lambda a,b: sp.exp(-t)*sp.Function('s%d%d'%(min(a,b),max(a,b)))(x,th))
def lieT(V,T):  # Lie derivative of covariant 2-tensor
    return sp.Matrix(4,4,lambda a,b: sum(V[c]*sp.diff(T[a,b],X[c]) + T[c,b]*sp.diff(V[c],X[a]) + T[a,c]*sp.diff(V[c],X[b]) for c in range(4)))
up=lambda T,V: [sum(gi[m,a]*T[a,b]*V[b] for a in range(4) for b in range(4)) for m in range(4)]
Jp=up(S,K); JH=up(S,H); LKSH=up(lieT(K,S),H)
divJH=sum(sp.diff(sq*JH[m],X[m]) for m in range(4))/sq
A=[[K[n]*JH[m]-JH[n]*K[m] for n in range(4)] for m in range(4)]
divA=[sum(sp.diff(sq*A[m][n],X[n]) for n in range(4))/sq for m in range(4)]
res=[sp.simplify(Jp[m]-(LKSH[m]-divA[m]-divJH*K[m])) for m in range(4)]
print('identity residuals:',res)
print('A^{x tau} tau-dependence:',sp.simplify(sp.diff(A[1][0],t)))
