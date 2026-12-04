(* P3c: NHEK Kinnersley-limit tetrad, spin coefficients from definitions (+--- conventions), compare with Kerr limit *)
{g0, g1} = Get["g0g1.m"];
X = {t, x, th, ph}; W = 1 + Cos[th]^2;
G = -g0; Gi = Simplify[Inverse[G]];
GamG = Simplify[Table[(1/2) Sum[Gi[[c, d]] (D[G[[d, a]], X[[b]]] + D[G[[d, b]], X[[a]]] - D[G[[a, b]], X[[d]]]), {d, 4}], {c, 4}, {a, 4}, {b, 4}]];
lu = {2/(x^2 - 1), 1, 0, -2/(x + 1)};
nu = {0, -(x^2 - 1)/(2 W), 0, 0};
mu = {0, 0, 1, I W/(2 Sin[th])}/(Sqrt[2] (1 + I Cos[th]));
mbu = ComplexExpand[Conjugate[mu]] // Simplify;
low[v_] := Simplify[G.v];
dotG[u_, v_] := Simplify[u.G.v];
Print["l.n=", dotG[lu, nu], " m.mb=", dotG[mu, mbu], " l.l=", dotG[lu, lu], " n.n=", dotG[nu, nu], " m.m=", dotG[mu, mu], " l.m=", dotG[lu, mu], " n.m=", dotG[nu, mu]];
(* covariant derivative of covector: nab[w][[a,b]] = nabla_b w_a *)
nab[wl_] := Table[D[wl[[a]], X[[b]]] - Sum[GamG[[c, a, b]] wl[[c]], {c, 4}], {a, 4}, {b, 4}];
ll = low[lu]; nl = low[nu]; ml = low[mu]; mbl = low[mbu];
Nl = nab[ll]; Nn = nab[nl]; Nm = nab[ml];
c3[T_, u_, v_] := Simplify[Sum[T[[a, b]] u[[a]] v[[b]], {a, 4}, {b, 4}]];  (* T_{a;b} u^a v^b *)
kap = c3[Nl, mu, lu]; rho = c3[Nl, mu, mbu]; sig = c3[Nl, mu, mu]; tau = c3[Nl, mu, nu];
nuc = -c3[Nn, mbu, nu]; muc = -c3[Nn, mbu, mu]; lam = -c3[Nn, mbu, mbu]; pic = -c3[Nn, mbu, lu];
eps = Simplify[(c3[Nl, nu, lu] - c3[Nm, mbu, lu])/2]; gam = Simplify[(c3[Nl, nu, nu] - c3[Nm, mbu, nu])/2];
alp = Simplify[(c3[Nl, nu, mbu] - c3[Nm, mbu, mbu])/2]; bet = Simplify[(c3[Nl, nu, mu] - c3[Nm, mbu, mu])/2];
r0 = -1/(1 - I Cos[th]);
pred = {"rho" -> 0, "mu" -> 0, "gam" -> x/(2 W), "bet" -> -Conjugate[r0] Cot[th]/(2 Sqrt[2]), "pi" -> I r0^2 Sin[th]/Sqrt[2],
   "tau" -> -I r0 Conjugate[r0] Sin[th]/Sqrt[2], "alp" -> I r0^2 Sin[th]/Sqrt[2] + r0 Cot[th]/(2 Sqrt[2])};
vals = {"kap" -> kap, "sig" -> sig, "lam" -> lam, "nu" -> nuc, "eps" -> eps, "rho" -> rho, "mu" -> muc, "gam" -> gam, "bet" -> bet, "pi" -> pic, "tau" -> tau, "alp" -> alp};
Do[Print[v[[1]], " = ", InputForm[FullSimplify[ComplexExpand[v[[2]]], Assumptions -> {x > 1, 0 < th < Pi}]]], {v, vals}];
Do[Print["check ", pr[[1]], ": ", FullSimplify[ComplexExpand[(pr[[1]] /. vals) - pr[[2]]], Assumptions -> {x > 1, 0 < th < Pi}]], {pr, pred}];
Put[{lu, nu, mu, mbu, ll, nl, ml, mbl, {kap, sig, lam, nuc, eps, rho, muc, gam, bet, pic, tau, alp}}, "tetrad_nhek.m"];
