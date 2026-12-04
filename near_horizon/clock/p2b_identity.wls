(* P2b: 4D weight-w identity.  Phi_V[G1(h)] vs w(w^2-1) dA/dx, V = d_t - w(x+w) d_x + c d_ph; clock term flux *)
{g0, g1} = Get["g0g1.m"];
X = {t, x, th, ph};
gi0 = Simplify[Inverse[g0]];
Gam0 = Simplify[Table[(1/2) Sum[gi0[[c, d]] (D[g0[[d, a]], X[[b]]] + D[g0[[d, b]], X[[a]]] - D[g0[[a, b]], X[[d]]]), {d, 4}], {c, 4}, {a, 4}, {b, 4}]];
linRic[h_, g_, gi_, Gam_] := Module[{hu, dG, dR},
  hu = gi.h;
  dG = Table[(1/2) Sum[gi[[c, d]] (D[h[[d, a]], X[[b]]] + D[h[[d, b]], X[[a]]] - D[h[[a, b]], X[[d]]]), {d, 4}] - Sum[hu[[c, d]] Gam[[d, a, b]], {d, 4}], {c, 4}, {a, 4}, {b, 4}];
  Table[Sum[D[dG[[c, a, b]], X[[c]]], {c, 4}] - Sum[D[dG[[c, a, c]], X[[b]]], {c, 4}] +
    Sum[Gam[[c, c, d]] dG[[d, a, b]] + dG[[c, c, d]] Gam[[d, a, b]] - Gam[[c, b, d]] dG[[d, a, c]] - dG[[c, b, d]] Gam[[d, a, c]], {c, 4}, {d, 4}], {a, 4}, {b, 4}]];
G1op[h_] := Module[{R1 = linRic[h, g0, gi0, Gam0]}, R1 - (1/2) g0 Sum[gi0[[i, j]] R1[[i, j]], {i, 4}, {j, 4}]];
sq = 2 Sin[th] (1 + Cos[th]^2);
SeedRandom[11]; rr := RandomInteger[{-4, 4}]; fx := rr + rr x + rr x^2;
mk[] := Module[{h = Table[0, {4}, {4}], hth},
  Do[h[[i, j]] = h[[j, i]] = fx (1 + rr Cos[th]^2 + rr Cos[th]^4), {i, 1, 2}, {j, i, 2}];
  hth = fx (1 + rr Cos[th]^2); h[[3, 3]] = hth;
  Do[h[[i, 3]] = h[[3, i]] = fx Sin[th] Cos[th] (1 + rr Cos[th]^2), {i, 1, 2}];
  Do[h[[i, 4]] = h[[4, i]] = fx Sin[th]^2 (1 + rr Cos[th]^2), {i, 1, 2}];
  h[[3, 4]] = h[[4, 3]] = fx Sin[th]^3 Cos[th];
  h[[4, 4]] = Sin[th]^2 hth + fx Sin[th]^4 (1 + rr Cos[th]^2); h];
area[h_] := 2 Pi Integrate[Simplify[2 Sin[th] (1/2) (h[[3, 3]]/g0[[3, 3]] + h[[4, 4]]/g0[[4, 4]])], {th, 0, Pi}];
out = OpenWrite["p2b_out.txt"];
Do[
  hs = mk[]; h = hs Exp[-w t];
  G1 = G1op[h];
  mixed = Table[Sum[gi0[[2, a]] G1[[a, b]], {a, 4}], {b, 4}] Exp[w t];
  fT = Simplify[sq mixed[[1]]]; fX = Simplify[sq mixed[[2]]]; fP = Simplify[sq mixed[[4]]];
  A = area[hs]; dA = D[A, x];
  Do[
    ft = NIntegrate[fT /. x -> xx, {th, 0, Pi}, WorkingPrecision -> 30, PrecisionGoal -> 20] 2 Pi;
    fxx = NIntegrate[fX /. x -> xx, {th, 0, Pi}, WorkingPrecision -> 30, PrecisionGoal -> 20] 2 Pi;
    fp = NIntegrate[fP /. x -> xx, {th, 0, Pi}, WorkingPrecision -> 30, PrecisionGoal -> 20] 2 Pi;
    lhs0 = ft - w (xx + w) fxx;  (* c = 0 part *)
    target = w (w^2 - 1) (dA /. x -> xx);
    csol = (target - lhs0)/fp;
    WriteString[out, "w=", w, " x=", xx, "  PhiH=", N[ft, 12], " PhiX=", N[fxx, 12], " PhiPhi=", N[fp, 12],
      "  w(w^2-1)A'=", N[target, 12], "  c needed=", N[csol, 15], "  (1+w)=", N[1 + w, 6], "\n"],
    {xx, {3/2, 4, 9}}],
  {w, {13/10, 7/10, 1/3}}, {rep, 1, 2}];
(* clock term at weight w *)
Do[
  hc = Table[0, {4}, {4}]; hc[[1, 1]] = (1 + Cos[th]^2) Exp[-w t];
  gfull = g0 + e g1; gif = Inverse[gfull];
  gser[ex_] := Normal[Series[ex, {e, 0, 1}]];
  gif = Map[gser, gif, {2}];
  Gamf = Map[gser, Table[(1/2) Sum[gif[[c, d]] (D[gfull[[d, a]], X[[b]]] + D[gfull[[d, b]], X[[a]]] - D[gfull[[a, b]], X[[d]]]), {d, 4}], {c, 4}, {a, 4}, {b, 4}], {3}];
  R1 = Map[gser, linRic[hc, gfull, gif, Gamf], {2}];
  G1c = Map[gser, R1 - (1/2) gfull Sum[gif[[i, j]] R1[[i, j]], {i, 4}, {j, 4}], {2}];
  G10 = Simplify[G1c /. e -> 0];
  C1 = Simplify[Coefficient[G1c, e, 1]];
  mixC = Table[Sum[gi0[[2, a]] C1[[a, b]], {a, 4}], {b, 4}] Exp[w t];
  V = {1, -w (x + w), 0, cc};
  fl = Simplify[sq Sum[mixC[[b]] V[[b]], {b, 4}]];
  FC = Simplify[2 Pi Integrate[fl, {th, 0, Pi}]];
  WriteString[out, "clock w=", w, ": G1_g0(clock) zero? ", Simplify[G10] === Table[0, {4}, {4}], "   Phi_V[C_w] = ", InputForm[Simplify[FC]], "\n"],
  {w, {13/10, 1, 1/3}}];
Close[out];
