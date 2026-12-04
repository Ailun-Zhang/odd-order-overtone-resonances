(* G2c: Kerr in throat coordinates to O(eps): tau=kappa v, r=1+eps x, phi_c = phit - OmegaH v, M=1 *)
a = Sqrt[1-e^2]; rp = 1+e; kap = e/(2(1+e)); OmH = a/(2(1+e));
r = 1 + e x; Sig = r^2 + a^2 Cos[th]^2; Del = r^2 - 2 r + a^2;
(* ingoing Kerr: coords (v,r,th,phit) *)
gK = {{-(1-2 r/Sig), 1, 0, -2 a r Sin[th]^2/Sig},
      {1, 0, 0, -a Sin[th]^2},
      {0, 0, Sig, 0},
      {-2 a r Sin[th]^2/Sig, -a Sin[th]^2, 0, ((r^2+a^2)^2 - a^2 Del Sin[th]^2) Sin[th]^2/Sig}};
(* Jacobian d(v,r,th,phit)/d(tau,x,th,phi):  v = tau/kap, r = 1+e x, phit = phi + OmH tau/kap *)
Jm = {{1/kap, 0, 0, 0}, {0, e, 0, 0}, {0, 0, 1, 0}, {OmH/kap, 0, 0, 1}};
g = Transpose[Jm].gK.Jm;
g0 = Simplify[Normal[Series[g, {e, 0, 0}]]];
g1 = Simplify[Coefficient[Normal[Series[g, {e, 0, 1}]], e, 1]];
Print["g0 = ", InputForm[g0]];
Print["g1 = ", InputForm[g1]];
Put[{g0, g1}, "g01.m"];
