# S1b: clock formula d/2 = W - k[t1+(x^2-1)t2], W=(x+1)[(x-1)F'-F], F''=-k t3 ; test on primaries
import sympy as sp
t, x, k = sp.symbols('tau x k', real=True)
g = sp.Matrix([[-(x**2-1), 1],[1,0]]); coords=[t,x]; gi=g.inv()
def lie_vec_tensor(Xi, T):
    # (L_X T)_ab = X^c d_c T_ab + T_cb d_a X^c + T_ac d_b X^c
    R = sp.zeros(2,2)
    for a in range(2):
        for b in range(2):
            R[a,b] = sum(Xi[c]*sp.diff(T[a,b],coords[c]) for c in range(2)) \
                   + sum(T[c,b]*sp.diff(Xi[c],coords[a]) + T[a,c]*sp.diff(Xi[c],coords[b]) for c in range(2))
    return R.applyfunc(sp.simplify)
Kp = [sp.exp(t), -sp.exp(t)*(x+1)]
Km = [sp.exp(-t), sp.exp(-t)*(x-1)]
H  = [1, 0]
print("K+ Killing:", lie_vec_tensor(Kp, g)); print("K- Killing:", lie_vec_tensor(Km, g))
# general weight-1 tensor
a1,a2,a3 = [sp.Function(n)(x) for n in ('a1','a2','a3')]
T = sp.exp(-t)*sp.Matrix([[a1,a2],[a2,a3]])
LT = lie_vec_tensor(Kp, T)
sol = sp.dsolve([sp.Eq(LT[0,0],0), sp.Eq(LT[0,1],0), sp.Eq(LT[1,1],0)], [a1,a2,a3])
print("primary weight-1 tensors:", sol)
