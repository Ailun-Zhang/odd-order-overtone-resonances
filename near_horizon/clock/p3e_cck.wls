(* P3e: IRG CCK reconstruction in NHEK; verify G1_g0(h)=0 with Psi = e^{-s t+i m ph} R(x) S(th), (R,S) from P3d' *)
{g0, g1} = Get["g0g1.m"];
{lu, nu, mu, mbu, ll, nl, ml, mbl, sc} = Get["tetrad_nhek.m"];
{kap, sig, lam, nuc, eps, rho, muc, gam, bet, pic, tau, alp} = sc;
X = {t, x, th, ph}; W = 1 + Cos[th]^2;
cj[e_] := ComplexExpand[Conjugate[e]];
Dl[f_] := Sum[lu[[a]] D[f, X[[a]]], {a, 4}]; Dm[f_] := Sum[mu[[a]] D[f, X[[a]]], {a, 4}];
alpb = Simplify[cj[alp]]; pib = Simplify[cj[pic]];
gi0 = Simplify[Inverse[g0]];
Gam0 = Simplify[Table[(1/2) Sum[gi0[[c, d]] (D[g0[[d, a]], X[[b]]] + D[g0[[d, b]], X[[a]]] - D[g0[[a, b]], X[[d]]]), {d, 4}], {c, 4}, {a, 4}, {b, 4}]];
linRic[h_] := Module[{hu, dG},
  hu = gi0.h;
  dG = Table[(1/2) Sum[gi0[[c, d]] (D[h[[d, a]], X[[b]]] + D[h[[d, b]], X[[a]]] - D[h[[a, b]], X[[d]]]), {d, 4}] - Sum[hu[[c, d]] Gam0[[d, a, b]], {d, 4}], {c, 4}, {a, 4}, {b, 4}];
  Table[Sum[D[dG[[c, a, b]], X[[c]]], {c, 4}] - Sum[D[dG[[c, a, c]], X[[b]]], {c, 4}] +
    Sum[Gam0[[c, c, d]] dG[[d, a, b]] + dG[[c, c, d]] Gam0[[d, a, b]] - Gam0[[c, b, d]] dG[[d, a, c]] - dG[[c, b, d]] Gam0[[d, a, c]], {c, 4}, {d, 4}], {a, 4}, {b, 4}]];
G1op[h_] := Module[{R1 = linRic[h]}, R1 - (1/2) g0 Sum[gi0[[i, j]] R1[[i, j]], {i, 4}, {j, 4}]];
ex = Exp[-s t + I m ph];
Psi = ex R[x] S[th];
op1 = Dm[Psi] + (4 bet + 3 tau) Psi;
cLL = Dm[op1] + (alpb + 3 bet - tau) op1;
cMM = Dl[Dl[Psi]];
cLM = Dl[op1] + (Dm[#] + (3 bet - alpb - pib - tau) #) &[Dl[Psi]];
sym[u_, v_] := Table[(u[[a]] v[[b]] + u[[b]] v[[a]])/2, {a, 4}, {b, 4}];
hP = -(Outer[Times, ll, ll] cLL + Outer[Times, ml, ml] cMM - sym[ll, ml] cLM);   (* +--- convention *)
h = -hP;  (* -+++ *)
G1 = G1op[h];
(* separated equations from P3d' *)
fx = (m^2 (x^2 - 1) + 8 (x^2 - 1 - 4 s x) - 4 I m (3 x^2 - 8 x + 5))/(4 (x^2 - 1));
ksep = Aa - m^2 - 2;
Rpp = (2 (s + x + I m (x - 1)) R'[x] + (fx + ksep) R[x])/(x^2 - 1);
ss = -2; cc = m/2;
swsph = cc^2 Cos[th]^2 - m^2/Sin[th]^2 - 2 cc ss Cos[th] - 2 m ss Cos[th]/Sin[th]^2 - ss^2 Cot[th]^2 + ss;
Spp = -Cot[th] S'[th] - (swsph + Aa) S[th];
rules = {R''[x] -> Rpp, S''[th] -> Spp};
red[e_] := Module[{f = e, k},
  Do[f = f /. {Derivative[n_][R][x] /; n >= 2 :> D[Rpp, {x, n - 2}] /. rules,
               Derivative[n_][S][th] /; n >= 2 :> D[Spp, {th, n - 2}] /. rules}, {6}]; f];
num = {s -> 0.37 + 1.21 I, m -> 2, Aa -> 0.83 - 0.41 I};
pts = {{x -> 1.7, th -> 0.9, t -> 0.3, ph -> 0.2}, {x -> 3.3, th -> 2.1, t -> -0.4, ph -> 1.1}};
G1n = Map[red, G1 /. num, {2}];
Do[
  vals = Flatten[G1n /. pt /. {R[x] -> 0.7 + 0.2 I, R'[x] -> -0.3 + 0.5 I, S[th] -> 1.1 - 0.4 I, S'[th] -> 0.25 + 0.6 I}];
  Print["max |G1| at point = ", Max[Abs[N[vals]]]], {pt, pts}];
hn = Flatten[h /. num /. pts[[1]] /. {R[x] -> 0.7 + 0.2 I, R'[x] -> -0.3 + 0.5 I, S[th] -> 1.1 - 0.4 I, S'[th] -> 0.25 + 0.6 I, R''[x] -> 0.1, S''[th] -> 0.2}];
Print["scale |h| ~ ", Max[Abs[N[hn]]]];
Put[{h}, "h_irg_symbolic.m"];
