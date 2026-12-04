# P3f: spin-weighted spheroidal S (s=-2, m=2, c=1) from the NHEK angular equation (P3d'):
#   (1-u^2)S'' - 2uS' + [u^2 + 4u - 2 - 4(1-u)/(1+u) + A] S = 0,  u = cos(th);  S = (1+u)^2 f(u)
# Galerkin in basis phi_n = (1+u)^2 P_n^{(0,4)}(u); weak form with weight 1 (self-adjoint Sturm-Liouville):
#   -int (1-u^2) S' T' + int [u^2+4u-2-4(1-u)/(1+u)] S T = -A int S T
import mpmath as mp, json
mp.mp.dps = 40
N = 26
def phi(n, u):  return (1+u)**2*mp.jacobi(n, 0, 4, u)
def dphi(n, u): return mp.diff(lambda v: phi(n, v), u)
xs, ws = [], []
# Gauss-Legendre nodes via mpmath polyroots-free approach: use mp.quad on each matrix element is slow; build nodes once
import numpy as np
gx, gw = np.polynomial.legendre.leggauss(80)
xs = [mp.mpf(v) for v in gx]; ws = [mp.mpf(v) for v in gw]
# refine nodes by Newton on P_80
for k in range(len(xs)):
    u = xs[k]
    for it in range(3):
        u = u - mp.legendre(80, u)/mp.diff(lambda v: mp.legendre(80, v), u)
    xs[k] = u
    ws[k] = 2/((1-u**2)*mp.diff(lambda v: mp.legendre(80, v), u)**2)
P = [[phi(n, u) for u in xs] for n in range(N)]
dP = [[dphi(n, u) for u in xs] for n in range(N)]
V = [u**2 + 4*u - 2 - 4*(1-u)/(1+u) for u in xs]
K = mp.matrix(N, N); M = mp.matrix(N, N)
for i in range(N):
    for j in range(i, N):
        kij = sum(ws[q]*(-(1-xs[q]**2)*dP[i][q]*dP[j][q] + V[q]*P[i][q]*P[j][q]) for q in range(len(xs)))
        mij = sum(ws[q]*P[i][q]*P[j][q] for q in range(len(xs)))
        K[i, j] = K[j, i] = kij; M[i, j] = M[j, i] = mij
# generalized eigenproblem  K c = -A M c  -> M^{-1/2}
L = mp.cholesky(M); Li = mp.inverse(L)
Ks = Li*K*Li.T
E, Q = mp.eighe(Ks)
As = sorted([-E[k] for k in range(N)], key=lambda a: a)
print('lowest A:', [mp.nstr(a, 15) for a in As[:4]])
k0 = max(range(N), key=lambda k: E[k])      # largest E = smallest A
A = -E[k0]
c = Li.T*Q[:, k0]
coef = [c[i] for i in range(N)]
norm = mp.sqrt(sum(ws[q]*sum(coef[n]*P[n][q] for n in range(N))**2 for q in range(len(xs))))
coef = [cc/norm for cc in coef]
delta = mp.sqrt(mp.mpf(7) - mp.mpf(9)/4 - A)
print('A =', mp.nstr(A, 20), '  delta =', mp.nstr(delta, 20), '  (angular solve: A=0.543690376, delta=2.05092896617799)')
print('tail coefficients:', [mp.nstr(abs(coef[n]), 3) for n in range(N-4, N)])
json.dump({'A': str(A), 'delta': str(delta), 'coef': [str(v) for v in coef], 'N': N}, open('angular_m2_s-2.json', 'w'))
