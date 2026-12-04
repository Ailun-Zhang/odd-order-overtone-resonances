(* G2c: O(eps) linearized Einstein tensor of the clock mode h = W e^{-tau} dtau^2 on near-NHEK; sphere reduction *)
a = Sqrt[1-e^2]; rp = 1+e; kap = e/(2(1+e)); OmH = a/(2(1+e));
r = 1 + e x; Sig = r^2 + a^2 Cos[th]^2; Del = r^2 - 2 r + a^2;
gK = {{-(1-2 r/Sig), 1, 0, -2 a r Sin[th]^2/Sig},{1, 0, 0, -a Sin[th]^2},{0, 0, Sig, 0},
      {-2 a r Sin[th]^2/Sig, -a Sin[th]^2, 0, ((r^2+a^2)^2 - a^2 Del Sin[th]^2) Sin[th]^2/Sig}};
Jm = {{1/kap, 0, 0, 0}, {0, e, 0, 0}, {0, 0, 1, 0}, {OmH/kap, 0, 0, 1}};
g = Transpose[Jm].gK.Jm;
gs = Normal[Series[g, {e, 0, 1}]]; g0 = Simplify[Coefficient[gs, e, 0]]; g1 = Simplify[Coefficient[gs, e, 1]]; Print["g0 has e: ", FreeQ[g0, e]];
X = {t, x, th, ph};
W = 1 + Cos[th]^2;
h = Table[0, {4}, {4}]; h[[1, 1]] = W Exp[-t];
gt = g0 + e g1 + lam h;
ric[gm_] := Module[{gi = Inverse[gm], Gam, R},
   Gam = Table[(1/2) Sum[gi[[i, l]] (D[gm[[l, j]], X[[k]]] + D[gm[[l, k]], X[[j]]] - D[gm[[j, k]], X[[l]]]), {l, 4}], {i, 4}, {j, 4}, {k, 4}];
   Table[Sum[D[Gam[[i, j, k]], X[[i]]], {i, 4}] - Sum[D[Gam[[i, j, i]], X[[k]]], {i, 4}] +
     Sum[Gam[[i, i, l]] Gam[[l, j, k]] - Gam[[i, k, l]] Gam[[l, j, i]], {i, 4}, {l, 4}], {j, 4}, {k, 4}]];
ser[expr_] := Normal[Series[expr, {e, 0, 1}, {lam, 0, 1}]];
gser = ser[gt];
R = ric[gser];
R = Map[ser, R, {2}];
R00 = Simplify[R /. lam -> 0]; Print["background Ricci O(1),O(e) zero: ", Simplify[R00] === Table[0, {4}, {4}]];
R1 = Simplify[Coefficient[R, lam, 1]];
gi0 = Inverse[g0 + e g1]; Rs = Simplify[ser[Sum[gi0[[i, j]] R1[[i, j]], {i, 4}, {j, 4}]]];
G1 = Simplify[Map[ser, R1 - (1/2) (g0 + e g1) Rs, {2}]];
Print["G1 at O(eps^0) zero (clock is pure gauge on NHEK): ", Simplify[G1 /. e -> 0] === Table[0, {4}, {4}]];
C1 = Simplify[Coefficient[G1, e, 1]];
Put[C1, "C1.m"];
sq = (1 + Cos[th]^2) Sin[th] ; (* sqrt(-g0) up to constant, g0 = 2 x (the NHEK metric in these coordinates) -> sqrt(-g0)=4*(1+cos^2) sin/2 *)
sq = Simplify[Sqrt[-Det[g0]], Assumptions -> 0 < th < Pi]; Print["sqrt(-g0) = ", sq];
gi = Simplify[Inverse[g0]];
mixed = Simplify[gi.C1];  (* C^a_b *)
Kp = {Exp[t], -Exp[t] (x + 1), 0, 2 Exp[t]};
fluxx = Simplify[Sum[mixed[[2, b]] Kp[[b]], {b, 4}]];
Fp = Simplify[2 Pi Integrate[sq fluxx, {th, 0, Pi}]];
Print["K+ flux of C1 per unit d, oint sqrt(-g0) C^x_nu K+^nu = ", Fp];
red = Table[Simplify[2 Pi Integrate[Simplify[sq mixed[[i, j]] Exp[t]], {th, 0, Pi}]], {i, 2}, {j, 2}];
Print["sphere-integrated e^tau C^a_b (a,b=tau,x): ", InputForm[red]];
(* JT comparison: clock in g2 = -(x^2-b)dtau^2+2dtaudx, b=1+lam e^{-tau}, Phi0 = x ; E = (g Box - nabla nabla - g)Phi *)
X2 = {t, x}; g2 = {{-(x^2 - (1 + lam Exp[-t])), 1}, {1, 0}}; gi2 = Inverse[g2];
Gam2 = Table[(1/2) Sum[gi2[[i, l]] (D[g2[[l, j]], X2[[k]]] + D[g2[[l, k]], X2[[j]]] - D[g2[[j, k]], X2[[l]]]), {l, 2}], {i, 2}, {j, 2}, {k, 2}];
Phi = x; Hs = Table[D[Phi, X2[[i]], X2[[j]]] - Sum[Gam2[[k, i, j]] D[Phi, X2[[k]]], {k, 2}], {i, 2}, {j, 2}];
box = Sum[gi2[[i, j]] Hs[[i, j]], {i, 2}, {j, 2}];
EJT = g2 box - Hs - g2 Phi;
EJT1 = Simplify[D[EJT, lam] /. lam -> 0];
mixJT = Simplify[(Inverse[g2 /. lam -> 0].EJT1) Exp[t]];
Print["JT clock terms e^tau E^a_b per unit d: ", InputForm[mixJT]];
fluxJT = Simplify[Sum[mixJT[[2, b]] {Exp[t], -Exp[t] (x + 1)}[[b]], {b, 2}] Exp[-t]];
Print["JT K+ flux of clock term per unit d: ", fluxJT];
