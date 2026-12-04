(* Lift the finite-temperature AdS2 clock to the full near-NHEK circle bundle.
   Warp and fiber radius may be arbitrary smooth functions of theta. *)
BeginPackage["NeutralSectorChecks`KerrLift`"];
Begin["`Private`"];
ClearAll["NeutralSectorChecks`KerrLift`Private`*"];
coords = {u, x, theta, phi};
fiber = {x-1, 0, 0, 1};
base = {{1-x^2, 1, 0, 0}, {1, 0, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 0}};
metric = warp[theta] (base + radius[theta]^2 Outer[Times,fiber,fiber]);
lift[h_] := {h, -x D[h,u]-D[h,{u,2}], 0, h+D[h,u]};
lieMetric[vec_] := Table[Sum[
    vec[[j]] D[metric[[a,b]],coords[[j]]] +
    metric[[j,b]] D[vec[[j]],coords[[a]]] +
    metric[[a,j]] D[vec[[j]],coords[[b]]],
    {j,4}], {a,4}, {b,4}];
act[vec_, fun_] := vec . Table[D[fun,c], {c,coords}];
bracket[v_,w_] := (act[v,#]& /@ w) - (act[w,#]& /@ v);
plus = lift[Exp[u]];
minus = lift[Exp[-u]];
weightGenerator = -lift[1];
targetMetric = SparseArray[{{1,1}->2 warp[theta] (h'[u]-h'''[u])},{4,4}];
clock = -d u Exp[-u]/4;
wave = Exp[-(p+I m)u+I m phi] (1+x)^(-p+I m);
daughter = wave Exp[-u] (1-(p-I m)/(p (1+x)));
checks = {
    lieMetric[lift[h[u]]] - Normal[targetMetric],
    bracket[plus,minus] - 2 weightGenerator,
    lift[clock]+d u minus/4+d Exp[-u] {0,2-x,0,1}/4,
    2(D[clock,u]-D[clock,{u,3}])-d Exp[-u],
    act[plus,wave]/wave, act[weightGenerator,wave]/wave-p,
    (act[minus,wave]+2p daughter)/wave
};
residuals = FullSimplify[checks,Assumptions->x>1 && p!=0];
Print[residuals];
End[];
EndPackage[];
If[AllTrue[Flatten[NeutralSectorChecks`KerrLift`Private`residuals], TrueQ[# == 0]&], True, $Failed]
