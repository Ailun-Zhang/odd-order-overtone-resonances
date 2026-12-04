(* (i) background Ricci of g0+e g1 to O(e) numerically; (ii) K+ flux of G1_NHEK(h) for generic weight-1 h vanishes *)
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
Rb = ric[g0 + e g1]; Rb1 = Map[Normal[Series[#, {e, 0, 1}]] &, Rb, {2}];
pts = {{x -> 1.7, th -> 0.6, t -> 0.3}, {x -> 3.1, th -> 2.2, t -> -0.4}};
Print["background Ricci (O(1)+O(e)) at sample points, max abs coeff: ",
  Max[Abs[Flatten[Table[CoefficientList[Rb1 /. p, e], {p, pts}]]]]];
(* (ii) generic weight-1 h on NHEK *)
SeedRandom[7]; rr := RandomInteger[{-5, 5}];
fx := rr + rr x + rr x^2; 
h = Table[0, {4}, {4}];
Do[h[[i, j]] = h[[j, i]] = Exp[-t] fx (1 + rr Cos[th]^2 + rr Cos[th]^4), {i, 1, 2}, {j, i, 2}];
h[[3, 3]] = Exp[-t] fx (1 + rr Cos[th]^2);
Do[h[[i, 3]] = h[[3, i]] = Exp[-t] fx Sin[th] Cos[th] (1 + rr Cos[th]^2), {i, 1, 2}];
Do[h[[i, 4]] = h[[4, i]] = Exp[-t] fx Sin[th]^2 (1 + rr Cos[th]^2), {i, 1, 3}];
h[[3, 4]] = h[[4, 3]] = Exp[-t] fx Sin[th]^3 Cos[th]; h[[4, 4]] = Exp[-t] fx Sin[th]^2 (1 + rr Cos[th]^2);
R = ric[g0 + lam h]; R1 = Map[D[#, lam] /. lam -> 0 &, R, {2}];
gi = Inverse[g0]; Rs = Sum[gi[[i, j]] R1[[i, j]], {i, 4}, {j, 4}];
G1 = R1 - (1/2) g0 Rs;
sq = Abs[5 Sin[th] + Sin[3 th]]/2;
Kp = {Exp[t], -Exp[t] (x + 1), 0, 2 Exp[t]};
fl = Sum[gi[[2, a1]] G1[[a1, b]] Kp[[b]], {a1, 4}, {b, 4}];
Do[val = NIntegrate[(sq fl) /. {x -> xx, t -> 0.37}, {th, 0, Pi}, WorkingPrecision -> 30, PrecisionGoal -> 20];
   Print["x=", xx, "  K+ flux of G1(h) (generic weight-1 h): ", val], {xx, {1, 2.5, 7}}];
(* control: H flux of same G1(h) is nonzero generically *)
flH = Sum[gi[[2, a1]] G1[[a1, 1]], {a1, 4}];
Print["control H flux at x=2.5: ", NIntegrate[(sq flH) /. {x -> 2.5, t -> 0.37}, {th, 0, Pi}, WorkingPrecision -> 30]];
