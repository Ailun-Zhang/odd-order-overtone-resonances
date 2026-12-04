(* P3e': IRG CCK in NHEK; verify G1_g0(h)=0; derivatives -> symbols, reduce with separated ODEs, then numbers *)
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
Psi = Exp[-s t + I m ph] R[x] S[th];
op1 = Dm[Psi] + (4 bet + 3 tau) Psi;
cLL = Dm[op1] + (alpb + 3 bet - tau) op1;
cMM = Dl[Dl[Psi]];
cLM = Dl[op1] + (Dm[#] + (3 bet - alpb - pib - tau) #) &[Dl[Psi]];
sym[u_, v_] := Table[(u[[a]] v[[b]] + u[[b]] v[[a]])/2, {a, 4}, {b, 4}];
hP = -(Outer[Times, ll, ll] cLL + Outer[Times, ml, ml] cMM - sym[ll, ml] cLM);
h = -hP;
G1 = G1op[h] Exp[s t - I m ph];
toSym = {Derivative[n_][R][x] :> rr[n], R[x] -> rr[0], Derivative[n_][S][th] :> sS[n], S[th] -> sS[0]};
G1s = G1 /. toSym;
fx = (m^2 (x^2 - 1) + 8 (x^2 - 1 - 4 s x) - 4 I m (3 x^2 - 8 x + 5))/(4 (x^2 - 1));
ksep = Aa - m^2 - 2;
ss = -2; cc = m/2;
swsph = cc^2 Cos[th]^2 - m^2/Sin[th]^2 - 2 cc ss Cos[th] - 2 m ss Cos[th]/Sin[th]^2 - ss^2 Cot[th]^2 + ss;
(* recursive derivative tables, in terms of rr[0], rr[1], sS[0], sS[1] *)
rD[0] = rr[0]; rD[1] = rr[1];
rD[2] = (2 (s + x + I m (x - 1)) rr[1] + (fx + ksep) rr[0])/(x^2 - 1);
dxR[e_] := D[e, x] + D[e, rr[0]] rr[1] + D[e, rr[1]] rD[2];
Do[rD[n] = dxR[rD[n - 1]], {n, 3, 5}];
sD[0] = sS[0]; sD[1] = sS[1];
sD[2] = -Cot[th] sS[1] - (swsph + Aa) sS[0];
dthS[e_] := D[e, th] + D[e, sS[0]] sS[1] + D[e, sS[1]] sD[2];
Do[sD[n] = dthS[sD[n - 1]], {n, 3, 5}];
num = {s -> 37/100 + 121/100 I, m -> 2, Aa -> 83/100 - 41/100 I};
Do[
  ptv = {x -> pt[[1]], th -> pt[[2]]};
  rtab = Table[rr[n] -> (rD[n] /. num /. ptv), {n, 2, 5}];
  stab = Table[sS[n] -> (sD[n] /. num /. ptv), {n, 2, 5}];
  vals = N[Expand[(G1s /. num /. ptv) /. rtab /. stab], 25];
  coefs = Flatten[Table[Coefficient[Coefficient[vals, rr[i]], sS[j]], {i, 0, 1}, {j, 0, 1}]];
  scale = N[Max[Abs[Flatten[(h Exp[s t - I m ph] /. toSym /. num /. ptv) /. rtab /. stab /. {rr[0] -> 1, rr[1] -> 1, sS[0] -> 1, sS[1] -> 1}]]]];
  Print["point ", pt, ": max |coef of G1| = ", Max[Abs[coefs]], "   (|h| scale ", scale, ")"],
  {pt, {{17/10, 9/10}, {33/10, 21/10}}}];
Put[h, "h_irg_symbolic.m"];
