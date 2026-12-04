(* P3a: separate the 4D massless scalar wave equation on NHEK g0; psi = e^{-s t + i m ph} R(x) S(th) *)
{g0, g1} = Get["g0g1.m"];
X = {t, x, th, ph};
gi0 = Simplify[Inverse[g0]]; sq = Simplify[Sqrt[-Det[g0]], Assumptions -> 0 < th < Pi];
Print["sqrt(-g0) = ", sq];
Print["g0inv = ", InputForm[gi0]];
psi = Exp[-s t + I m ph] R[x] S[th];
box = Simplify[Sum[D[sq gi0[[a, b]] D[psi, X[[b]]], X[[a]]], {a, 4}, {b, 4}]/sq/psi];
Print["box psi/psi = ", InputForm[Collect[Expand[box (1 + Cos[th]^2)], {R''[x], R'[x], S''[th], S'[th]}, Simplify]]];
