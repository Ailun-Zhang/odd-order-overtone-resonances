(* P4 library: numeric pipeline for the gravitational m=0 source of the (2,2) NHEK mode *)
prec = 40;
{aR, aX, aT, aXX, aXT, aTT} = Get["amp_reduced.m"];
{g0s, dg0s, ddg0s} = Get["g0_derivs.m"];
{lu, nu, mu, mbu, ll, nl, ml, mbl, sc} = Get["tetrad_nhek.m"];
js = Import["angular_m2_s-2.json", "RawJSON"];
toNum[str_] := SetPrecision[ToExpression[StringReplace[str, {"e" -> "*^"}]], prec];
AaV = toNum[js["A"]]; deltaV = toNum[js["delta"]]; coefV = toNum /@ js["coef"];
S1f[tv_] := Module[{u = Cos[tv]}, (1 + u)^2 Sum[coefV[[n + 1]] JacobiP[n, 0, 4, u], {n, 0, Length[coefV] - 1}]];
S1poly[uq_] = (1 + uq)^2 Sum[coefV[[n + 1]] JacobiP[n, 0, 4, uq], {n, 0, Length[coefV] - 1}];
dS1poly[uq_] = D[S1poly[uq], uq];
S1pf[tv_] := -Sin[tv] dS1poly[Cos[tv]];
mV = 2; pV = 1/2 - I deltaV; s0V = pV + I mV;
R1sym[xx_, sv_] := Module[{Ao = 5/2 - I mV - I deltaV, Bp = 5/2 - I mV + I deltaV, C = 3 - sv},
   (xx - 1)^2 (xx + 1)^2 ((xx - 1)/2)^(-Ao) Hypergeometric2F1[Ao, Ao - C + 1, Ao - Bp + 1, 2/(1 - xx)]];
R1vals[xv_, sv_] := Module[{zq, e}, e = R1sym[zq, sv]; N[{e, D[e, zq]} /. zq -> xv, prec]];
fA = Function[{xv, tv, sv, r0, r1, s0, s1}, Evaluate[{aR, aX, aT, aXX, aXT, aTT} /. {m -> 2, Aa -> AaV} /. {x -> xv, th -> tv, s -> sv, rr[0] -> r0, rr[1] -> r1, sS[0] -> s0, sS[1] -> s1}]];
fB = Function[{xv, tv, sv, r0, r1, s0, s1}, Evaluate[{aR, aX, aT, aXX, aXT, aTT} /. {m -> -2, Aa -> AaV} /. {x -> xv, th -> tv, s -> sv, rr[0] -> r0, rr[1] -> r1, sS[0] -> s0, sS[1] -> s1}]];
(* full partial-derivative data {h, dh[[c]], ddh[[c,d]]} for a field E*a, E = exp(-sv t + I mm ph), at t=ph=0 *)
fieldData[dat_, sv_, mm_] := Module[{a, ax, at, axx, axt, att, dh, ddh, kt = -sv, kp = I mm},
   {a, ax, at, axx, axt, att} = dat;
   dh = {kt a, ax, at, kp a};
   ddh = {{kt^2 a, kt ax, kt at, kt kp a}, {kt ax, axx, axt, kp ax}, {kt at, axt, att, kp at}, {kt kp a, kp ax, kp at, kp^2 a}};
   {a, dh, ddh}];
bg[xv_, tv_] := Module[{rep = {x -> xv, th -> tv}}, N[{g0s, dg0s, ddg0s} /. rep, prec]];
trunc[e_] := Expand[e] /. {l1^k_ /; k >= 2 -> 0, l2^k_ /; k >= 2 -> 0};
(* curvature from metric data: g, dg[[c]] = d_c g, ddg[[c,d]] = d_c d_d g, ginv *)
curv[gm_, dgm_, ddgm_, gim_] := Module[{Gam, dgi, dGam, Riem},
   Gam = Table[trunc[(1/2) Sum[gim[[a, d]] (dgm[[b, d, c]] + dgm[[c, d, b]] - dgm[[d, b, c]]), {d, 4}]], {a, 4}, {b, 4}, {c, 4}];
   dgi = Table[trunc /@ # & /@ (-gim.dgm[[e]].gim), {e, 4}];
   dGam = Table[trunc[(1/2) Sum[dgi[[e, a, d]] (dgm[[b, d, c]] + dgm[[c, d, b]] - dgm[[d, b, c]]) + gim[[a, d]] (ddgm[[e, b, d, c]] + ddgm[[e, c, d, b]] - ddgm[[e, d, b, c]]), {d, 4}]], {e, 4}, {a, 4}, {b, 4}, {c, 4}];
   Riem = Table[trunc[dGam[[c, a, d, b]] - dGam[[d, a, c, b]] + Sum[Gam[[a, c, e]] Gam[[e, d, b]] - Gam[[a, d, e]] Gam[[e, c, b]], {e, 4}]], {a, 4}, {b, 4}, {c, 4}, {d, 4}];
   Riem];
(* metric data for g0 + l1 f1 + l2 f2 *)
pertMetric[bgd_, f1_, f2_] := Module[{g0n, dg0n, ddg0n, del, ddel, dddel, gi0n, gim},
   {g0n, dg0n, ddg0n} = bgd;
   del = l1 f1[[1]] + l2 f2[[1]]; ddel = l1 f1[[2]] + l2 f2[[2]]; dddel = l1 f1[[3]] + l2 f2[[3]];
   gi0n = Inverse[g0n];
   gim = Map[trunc, gi0n - gi0n.del.gi0n + gi0n.del.gi0n.del.gi0n, {2}];
   {g0n + del, dg0n + ddel, ddg0n + dddel, gim}];
zeroF = {ConstantArray[0, {4, 4}], ConstantArray[0, {4, 4, 4}], ConstantArray[0, {4, 4, 4, 4}]};
linRiemannLower[bgd_, f_] := Module[{gm, dgm, ddgm, gim, Ri, low},
   {gm, dgm, ddgm, gim} = pertMetric[bgd, f, zeroF];
   Ri = curv[gm, dgm, ddgm, gim];
   low = Table[trunc[Sum[gm[[a, e]] Ri[[e, b, c, d]], {e, 4}]], {a, 4}, {b, 4}, {c, 4}, {d, 4}];
   Coefficient[low, l1]];
linRicci[bgd_, f_] := Module[{gm, dgm, ddgm, gim, Ri},
   {gm, dgm, ddgm, gim} = pertMetric[bgd, f, zeroF];
   Ri = curv[gm, dgm, ddgm, gim];
   Coefficient[Table[trunc[Sum[Ri[[a, b, a, d]], {a, 4}]], {b, 4}, {d, 4}], l1]];
weyl[R4_, A1_, A2_, A3_, A4_] := Sum[R4[[a, b, c, d]] A1[[a]] A2[[b]] A3[[c]] A4[[d]], {a, 4}, {b, 4}, {c, 4}, {d, 4}];
(* m=0 source S = -(l1 l2 coefficient of G[g0 + l1 h + l2 hbar]) *)
source[bgd_, f_, fc_] := Module[{gm, dgm, ddgm, gim, Ri, Ric, sc, G},
   {gm, dgm, ddgm, gim} = pertMetric[bgd, f, fc];
   Ri = curv[gm, dgm, ddgm, gim];
   Ric = Table[trunc[Sum[Ri[[a, b, a, d]], {a, 4}]], {b, 4}, {d, 4}];
   sc = trunc[Sum[gim[[a, c]] Ric[[a, c]], {a, 4}, {c, 4}]];
   G = Table[trunc[Ric[[a, b]] - (1/2) gm[[a, b]] sc], {a, 4}, {b, 4}];
   -Coefficient[Coefficient[G, l1], l2]];
