(* z=1/(1+r/k) is real, 0<z<=1/2. Complex powers use the real logarithm. *)
BeginPackage["NeutralSectorChecks`Projection`"];
Begin["`Private`"];
ClearAll["NeutralSectorChecks`Projection`Private`*"];
a = p - I e;
massSquared = p (p - 1) + e^2;
nu0 = e - I p;
(* u(z) multiplies R0=(1+x)^(-a), where x=r/k. *)
dx[u_] := -z (a u + z D[u, z]);
x = 1/z - 1;
radial[u_, s_] := Together[
  (x^2 - 1) dx[dx[u]] +
  (2 x - 2 I e (x - 1) - 2 I (nu0 + I s)) dx[u] -
  (massSquared + I e) u
];
direct = dx[dx[1]];
daughter = 1 - a z/p;
meromorphic = -(p + a s z)/(2 s (s + 1));
pole = Limit[(s + 1) meromorphic, s -> -1];
(* A regular secular solution modulo the homogeneous daughter.
   The operator on t Exp[s t] adds 2 dx of the coefficient of t. *)
particular = -(p - 3 a z)/4 + t (p/2) daughter;
checks = <|
  "fundamental" -> radial[1, 0],
  "daughter" -> radial[daughter, -1],
  "direct_force" -> Together[direct - a (a + 1) z^2],
  "all_detunings" -> Together[radial[meromorphic, s] - direct],
  "pole_is_daughter" -> Together[pole - p daughter/2],
  "resonant_equation" -> Together[
    radial[particular, -1] + 2 dx[D[particular, t]] - direct
  ],
  "isometry_at_positive_one" -> Together[Limit[meromorphic, s -> 1] + (p + a z)/4],
  "clock" -> Together[2 (D[-t Exp[-t]/4, t] - D[-t Exp[-t]/4, {t, 3}]) - Exp[-t]],
  "direct_primary" -> Together[radial[z/(2 p), -1] - z]
|>;
Print[checks];
parameterRules = {p -> 1/2 - I 205092896617799/100000000000000, e -> 2};
Print[N[({p/2, Abs[p/2], (p + I e)/4, Abs[(p + I e)/4]} /. parameterRules), 14]];

(* JT control uses the same positive kappa and r>0.  The common factor
   8 Pi G |p|^2 |B|^2 is divided out on both sides. *)
fBlack = r^2 - k^2;
phiControl = -Exp[-k v]/(r+k);
rrControl = -D[phiControl, {r,2}];
vrControl = D[phiControl,v,r] + fBlack D[phiControl,{r,2}] +
  r D[phiControl,r] - phiControl;
rvControl = -D[phiControl,{v,2}] - fBlack D[phiControl,v,r] + r D[phiControl,v];
controlChecks = Together /@ {
  rrControl - 2 Exp[-k v]/(r+k)^3,
  vrControl - 2 k Exp[-k v]/(r+k)^2,
  rvControl - 2 k r Exp[-k v]/(r+k)
};
Print[controlChecks];
End[];
EndPackage[];
If[AllTrue[Join[Values[NeutralSectorChecks`Projection`Private`checks], NeutralSectorChecks`Projection`Private`controlChecks], TrueQ[# == 0]&], True, $Failed]
