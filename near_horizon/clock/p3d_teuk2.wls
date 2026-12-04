(* P3d': separate NP psi4 eq: psi4 = r0^4 e^{-s t+i m ph} R S; identify radial operator and spin-weighted spheroidal *)
{g0, g1} = Get["g0g1.m"];
{lu, nu, mu, mbu, ll, nl, ml, mbl, sc} = Get["tetrad_nhek.m"];
{kap, sig, lam, nuc, eps, rho, muc, gam, bet, pic, tau, alp} = sc;
X = {t, x, th, ph}; W = 1 + Cos[th]^2;
cj[e_] := ComplexExpand[Conjugate[e]];
r0 = -1/(1 - I Cos[th]); psi2 = r0^3;
Dl[f_] := Sum[lu[[a]] D[f, X[[a]]], {a, 4}]; Dn[f_] := Sum[nu[[a]] D[f, X[[a]]], {a, 4}];
Dm[f_] := Sum[mu[[a]] D[f, X[[a]]], {a, 4}]; Dmb[f_] := Sum[mbu[[a]] D[f, X[[a]]], {a, 4}];
taub = Simplify[cj[tau]]; betb = Simplify[cj[bet]];
ex = Exp[-s t + I m ph];
P4 = r0^4 ex R[x] S[th];
T4 = Dn[Dl[P4]] + 2 gam Dl[P4] - (Dmb[#] + (-taub + betb + 3 alp + 4 pic) #) &[Dm[P4] + (-tau + 4 bet) P4] - 3 psi2 P4;
E2 = Simplify[T4 2 W/(r0^4 ex)];
E2 = Expand[E2 /. {R[x] -> r, R'[x] -> r1, R''[x] -> r2, S[th] -> sS, S'[th] -> s1, S''[th] -> s2}];
cR2 = Simplify[Coefficient[E2, r2]]; cR1 = Simplify[Coefficient[E2, r1]];
cS2 = Simplify[Coefficient[E2, s2]]; cS1 = Simplify[Coefficient[E2, s1]];
c0 = Simplify[Coefficient[Coefficient[E2, r], sS] /. {r1 -> 0, r2 -> 0, s1 -> 0, s2 -> 0}];
Print["coef R'' S: ", cR2, "   coef R' S: ", cR1];
Print["coef R S'': ", cS2, "   coef R S': ", cS1];
c0t = TrigReduce[c0]; 
(* split c0 = f(x) + g(th): f = c0 - g, g from x-derivative test *)
Print["d_x d_th c0 = ", Simplify[D[c0, x, th]]];
fx = Simplify[c0 - (c0 /. x -> 2) + (c0 /. {x -> 2, th -> Pi/2})]; gth = Simplify[c0 - fx];
Print["radial potential f(x) = ", InputForm[Simplify[fx]]];
Print["angular potential g(th) = ", InputForm[FullSimplify[gth]]];
(* compare with spin-weighted spheroidal operator, spin ss=-2, c=m/2: (1/sin)(sin S')' + (c^2cos^2 - m^2/sin^2 - 2 c ss cos - 2 m ss cos/sin^2 - ss^2 cot^2 + ss + A) S *)
ss = -2; cc = m/2;
swsph = cc^2 Cos[th]^2 - m^2/Sin[th]^2 - 2 cc ss Cos[th] - 2 m ss Cos[th]/Sin[th]^2 - ss^2 Cot[th]^2 + ss;
Print["g(th)/coefS'' - swsph (should be const) = ", FullSimplify[TrigExpand[gth/cS2 - swsph]]];
