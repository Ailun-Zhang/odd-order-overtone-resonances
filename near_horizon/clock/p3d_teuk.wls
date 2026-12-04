(* P3d: separate NP psi4 Teukolsky eq in NHEK for psi4 = r0^4 e^{-s t+i m ph} R(x) S(th) *)
{g0, g1} = Get["g0g1.m"];
{lu, nu, mu, mbu, ll, nl, ml, mbl, sc} = Get["tetrad_nhek.m"];
{kap, sig, lam, nuc, eps, rho, muc, gam, bet, pic, tau, alp} = sc;
X = {t, x, th, ph}; W = 1 + Cos[th]^2;
cj[e_] := ComplexExpand[Conjugate[e]] /. {Conjugate[s] -> sb};
r0 = -1/(1 - I Cos[th]); psi2 = r0^3;
Dl[f_] := Sum[lu[[a]] D[f, X[[a]]], {a, 4}]; Dn[f_] := Sum[nu[[a]] D[f, X[[a]]], {a, 4}];
Dm[f_] := Sum[mu[[a]] D[f, X[[a]]], {a, 4}]; Dmb[f_] := Sum[mbu[[a]] D[f, X[[a]]], {a, 4}];
taub = Simplify[cj[tau]]; betb = Simplify[cj[bet]]; alpb = Simplify[cj[alp]]; pib = Simplify[cj[pic]];
ex = Exp[-s t + I m ph];
P4 = r0^4 ex R[x] S[th];
T4 = Dn[Dl[P4]] + 2 gam Dl[P4] - (Dmb[#] + (-taub + betb + 3 alp + 4 pic) #) &[Dm[P4] + (-tau + 4 bet) P4] - 3 psi2 P4;
E4 = Simplify[T4/(r0^4 ex R[x] S[th])];
(* try to separate: multiply by candidate factor and split *)
Do[
  Ef = Expand[Simplify[E4 fac]];
  rad = Select[Ef, FreeQ[#, th] &]; ang = Simplify[Ef - rad];
  Print["factor ", fac, ": angular part free of x? ", FreeQ[Simplify[ang], x]];
  Print["  radial part: ", InputForm[Collect[Simplify[rad], {R''[x], R'[x]}, Simplify]]];
  Print["  angular part: ", InputForm[Collect[Simplify[ang], {S''[th], S'[th]}, Simplify]]],
  {fac, {2 W, W}}];
