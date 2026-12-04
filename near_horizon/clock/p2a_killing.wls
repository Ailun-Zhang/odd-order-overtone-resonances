(* P2a: NHEK (gaps g0 = 2 x G2a metric), Killing vectors H, dphi, K+, K-; near-NHEK g1 from exact Kerr *)
X = {t, x, th, ph};
W = 1 + Cos[th]^2; Lam = 2 Sin[th]/(1 + Cos[th]^2);
g2 = {{-(x^2 - 1), 1}, {1, 0}};
g0 = Table[0, {4}, {4}];
g0[[1, 1]] = W (-(x^2 - 1)) + W Lam^2 (x - 1)^2; g0[[1, 2]] = g0[[2, 1]] = W;
g0[[3, 3]] = W; g0[[4, 4]] = W Lam^2; g0[[1, 4]] = g0[[4, 1]] = W Lam^2 (x - 1);
g0 = Simplify[g0];
lie[V_, g_] := Table[Sum[V[[c]] D[g[[a, b]], X[[c]]] + g[[c, b]] D[V[[c]], X[[a]]] + g[[a, c]] D[V[[c]], X[[b]]], {c, 4}], {a, 4}, {b, 4}];
(* general ansatz K = e^{s t}(A(x), B(x), 0, C(x)) *)
Do[
  K = Exp[sg t] {1, B0 + B1 x, 0, C0};
  eqs = Flatten[Simplify[lie[K, g0] Exp[-sg t]]];
  sol = Solve[Thread[Flatten[CoefficientList[Numerator[Together[TrigExpand[#]]], {x, Cos[th], Sin[th]}] & /@ eqs] == 0], {B0, B1, C0}];
  Print["sign ", sg, ": ", sol], {sg, {1, -1}}];
(* near-NHEK g1 from exact Kerr, as in gaps g2c_clock.wls *)
a = Sqrt[1 - e^2]; kap = e/(2 (1 + e)); OmH = a/(2 (1 + e)); r = 1 + e x; Sig = r^2 + a^2 Cos[th]^2; Del = r^2 - 2 r + a^2;
gK = {{-(1 - 2 r/Sig), 1, 0, -2 a r Sin[th]^2/Sig}, {1, 0, 0, -a Sin[th]^2}, {0, 0, Sig, 0},
   {-2 a r Sin[th]^2/Sig, -a Sin[th]^2, 0, ((r^2 + a^2)^2 - a^2 Del Sin[th]^2) Sin[th]^2/Sig}};
Jm = {{1/kap, 0, 0, 0}, {0, e, 0, 0}, {0, 0, 1, 0}, {OmH/kap, 0, 0, 1}};
g = Transpose[Jm].gK.Jm;
gs = Normal[Series[g, {e, 0, 1}]];
g0K = Simplify[Coefficient[gs, e, 0]]; g1 = Simplify[Coefficient[gs, e, 1]];
Print["g0K - g0 = ", Simplify[g0K - g0]];
Print["g1 = ", InputForm[g1]];
Put[{g0, g1}, "g0g1.m"];
