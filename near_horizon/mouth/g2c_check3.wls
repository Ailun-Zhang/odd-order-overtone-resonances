(* (i) background Ricci of g0+e g1 to O(e) at exact points; (ii) K+ flux of G1_NHEK(h): regular vs conical h *)
a = Sqrt[1-e^2]; kap = e/(2(1+e)); OmH = a/(2(1+e)); r = 1 + e x; Sig = r^2 + a^2 Cos[th]^2; Del = r^2 - 2 r + a^2;
gK = {{-(1-2 r/Sig), 1, 0, -2 a r Sin[th]^2/Sig},{1, 0, 0, -a Sin[th]^2},{0, 0, Sig, 0},
      {-2 a r Sin[th]^2/Sig, -a Sin[th]^2, 0, ((r^2+a^2)^2 - a^2 Del Sin[th]^2) Sin[th]^2/Sig}};
Jm = {{1/kap, 0, 0, 0}, {0, e, 0, 0}, {0, 0, 1, 0}, {OmH/kap, 0, 0, 1}};
g = Transpose[Jm].gK.Jm; gs = Normal[Series[g, {e, 0, 1}]]; g0 = Simplify[Coefficient[gs, e, 0]]; g1 = Simplify[Coefficient[gs, e, 1]];
X = {t, x, th, ph};
ric[gm_] := Module[{gi = Inverse[gm], Gam},
   Gam = Table[(1/2) Sum[gi[[i, l]] (D[gm[[l, j]], X[[k]]] + D[gm[[l, k]], X[[j]]] - D[gm[[j, k]], X[[l]]]), {l, 4}], {i, 4}, {j, 4}, {k, 4}];
   Table[Sum[D[Gam[[i, j, k]], X[[i]]], {i, 4}] - Sum[D[Gam[[i, j, i]], X[[k]]], {i, 4}] +
     Sum[Gam[[i, i, l]] Gam[[l, j, k]] - Gam[[i, k, l]] Gam[[l, j, i]], {i, 4}, {l, 4}], {j, 4}, {k, 4}]];
out = OpenWrite["g2c_check3_out.txt"];
Rb = ric[g0 + e g1];
vals = Flatten[Table[Simplify[Normal[Series[Rb /. p, {e, 0, 1}]]], {p, {{x -> 17/10, th -> 3/5}, {x -> 31/10, th -> 11/5}}}]];
WriteString[out, "background Ricci of g0+e g1 through O(e) at 2 exact points (all zero?): ", ToString[Union[Simplify[vals]]], "\n"];
SeedRandom[7]; rr := RandomInteger[{-5, 5}]; fx := rr + rr x + rr x^2;
mk[reg_] := Module[{h = Table[0, {4}, {4}], hth},
  Do[h[[i, j]] = h[[j, i]] = Exp[-t] fx (1 + rr Cos[th]^2 + rr Cos[th]^4), {i, 1, 2}, {j, i, 2}];
  hth = Exp[-t] fx (1 + rr Cos[th]^2); h[[3, 3]] = hth;
  Do[h[[i, 3]] = h[[3, i]] = Exp[-t] fx Sin[th] Cos[th] (1 + rr Cos[th]^2), {i, 1, 2}];
  Do[h[[i, 4]] = h[[4, i]] = Exp[-t] fx Sin[th]^2 (1 + rr Cos[th]^2), {i, 1, 2}];
  h[[3, 4]] = h[[4, 3]] = Exp[-t] fx Sin[th]^3 Cos[th];
  h[[4, 4]] = If[reg, Sin[th]^2 hth + Exp[-t] fx Sin[th]^4 (1 + rr Cos[th]^2), Exp[-t] fx Sin[th]^2 (1 + rr Cos[th]^2)];
  h];
gi = Inverse[g0]; sq = (5 Sin[th] + Sin[3 th])/2; Kp = {Exp[t], -Exp[t] (x + 1), 0, 2 Exp[t]};
Do[
  h = mk[reg];
  R = ric[g0 + lam h]; R1 = Map[D[#, lam] /. lam -> 0 &, R, {2}];
  Rs = Sum[gi[[i, j]] R1[[i, j]], {i, 4}, {j, 4}]; G1 = R1 - (1/2) g0 Rs;
  fl = Simplify[Sum[gi[[2, a1]] G1[[a1, b]] Kp[[b]], {a1, 4}, {b, 4}]];
  flH = Simplify[Sum[gi[[2, a1]] G1[[a1, 1]], {a1, 4}]];
  Do[WriteString[out, "regular=", reg, " x=", xx, " K+ flux: ", ToString[N[NIntegrate[Rationalize[(sq fl) /. {x -> xx, t -> 37/100}], {th, 0, Pi}, WorkingPrecision -> 40, PrecisionGoal -> 25], 20]],
     "   H flux (control): ", ToString[N[NIntegrate[Rationalize[(sq flH) /. {x -> xx, t -> 37/100}], {th, 0, Pi}, WorkingPrecision -> 40, PrecisionGoal -> 25], 20]], "\n"], {xx, {1, 5/2, 7}}],
  {reg, {True, False}}];
Close[out];
