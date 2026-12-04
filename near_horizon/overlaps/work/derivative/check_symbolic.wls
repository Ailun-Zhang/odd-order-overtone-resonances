(* Exact identities used in the two-derivative wave-map calculation. *)
Module[{sigma, x, y, lam, z, zb, gammaZZ, curvature, t, u, pol, g, nu, m,
  nearRaw, nearReduced, rp, rm, delta, eps, v, r, w, a, hprimeTimesDelta,
  metricTime, metricCross, assumptions, checks, h, p},
sigma = -Log[1 + lam (x^2 + y^2)/2];
curvature = -Exp[-2 sigma] (D[sigma, {x, 2}] + D[sigma, {y, 2}]);
gammaZZ = 2 D[-Log[1 + lam z zb/2], z];
(* u=0 is the future horizon, t=1-u, g=t P'-p P. *)
t = 1-u;
nearRaw = u (g-I nu t pol/(2 u))^2 + (m u+nu t/2)^2 pol^2/u;
nearReduced = u g^2-I nu t g pol+(m^2 u+m nu t) pol^2;
rp = 1+eps; rm=1-eps; delta=2 eps;
v = t/delta; r=rm+1/v;
w = (a m + delta nu/2)/(2 rp);
hprimeTimesDelta=(r-rp)(r+rp)-2 rp;
(* Σg^{tau,tau}=-8rp(r+rp)v+a^2 sinθ^2,
   Σg^{tau,psi}=-a(r+rp+2)v. *)
metricTime = 8 rp w^2 (r+rp) v - 2 w m a (r+rp+2) v;
metricCross = v^3 (w hprimeTimesDelta+m a);
assumptions = 0<u<1 && 0<eps<1 && Element[{m,eps,lam,x,y}, Reals];
checks = {
  curvature-2 lam,
  gammaZZ + lam zb/(1+lam z zb/2),
  nearRaw-nearReduced,
  (nearReduced /. {nu->m-I p,pol->1,g->-p})-(m^2+p^2),
  metricTime-2 w (m a+delta nu+2 nu t),
  metricCross-(w u (2 v^2+v)-nu t v^2/2),
  (h-I m-1)+(2-2h)-(1-h-I m)
};
FullSimplify[checks, Assumptions->assumptions && 1+lam (x^2+y^2)/2>0 &&
  1+lam z zb/2!=0]
]
