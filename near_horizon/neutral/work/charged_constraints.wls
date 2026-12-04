(* Finite-temperature JT-Maxwell, in units L=1, tau=kappa v, x=r/kappa.
   Unit |B|^2.  Real delta,e,G2>0, gF2>0, q nonzero, x>1. *)
BeginPackage["NeutralSectorChecks`Charged`"];
Begin["`Private`"];
ClearAll["NeutralSectorChecks`Charged`Private`*"];
coords = {u, x};
z = x + 1;
blackening = x^2 - 1;
metric = {{-blackening, 1}, {1, 0}};
inverse = Inverse[metric];
connection = Table[Sum[inverse[[i,j]] (
    D[metric[[j,a]],coords[[b]]] + D[metric[[j,b]],coords[[a]]] -
    D[metric[[a,b]],coords[[j]]])/2, {j,2}], {i,2}, {a,2}, {b,2}];

p = 1/2 - I delta;
power = 1/4 + delta^2;
exponent = p - I e;
radialPower = 1/4 + (delta + e)^2;
amplitude = Exp[-u];
density = amplitude/z;
normal = {1, 1/z};
timeForm = {x, -1/z};
fieldChange = 2 gF2 q (delta amplitude - (delta + e) density);
dilatonChange = 8 Pi g2 (2 e delta amplitude - radialPower density);
electricPressure = -(e/q) fieldChange/gF2;
stress = 2 density (power Outer[Times,normal,normal] +
    e^2 Outer[Times,timeForm,timeForm] -
    e delta (Outer[Times,normal,timeForm] + Outer[Times,timeForm,normal])) +
    electricPressure metric;
current = inverse . (2 q density (-delta normal + e timeForm));
hessian = Table[D[dilatonChange,coords[[i]],coords[[j]]] -
    Sum[connection[[k,i,j]] D[dilatonChange,coords[[k]]], {k,2}], {i,2}, {j,2}];
jtResidual = metric Tr[inverse.hessian] - hessian -
    metric dilatonChange - 8 Pi g2 stress;
maxwellResidual = {-D[fieldChange,x],D[fieldChange,u]}/gF2-current;

beta = 2 gF2 q^2;
potential = beta (delta (x-1) - (delta+e) Log[z/2]);
daughterOperator[h_] := z (z-2) D[h,{x,2}] +
    2 ((1-p) z+exponent-2) D[h,x] + 2 exponent h/z;
kg[h_, weight_] := D[blackening D[h,x],x] -
    2 (weight+I e x) D[h,x] - (I e+e^2+p (p-1)) h;
fundamental = z^(-exponent);
constantPart = delta-e+(delta+e)/(2 exponent);
particular = I beta ((delta+e) Log[z/2]+constantPart);
source = I (D[potential,x] - 2 exponent potential/z);
equations = {
  jtResidual, maxwellResidual, D[potential,x]-q fieldChange/amplitude,
  kg[fundamental,p]/fundamental, daughterOperator[1-exponent/(p z)],
  kg[fundamental/z,p+1]/(fundamental/z)-2p,
  daughterOperator[particular]-source
};
residuals = FullSimplify[equations,
  Assumptions -> x>1 && Element[{u,delta,e,gF2,q,g2},Reals] && q!=0];
Print[residuals];
Print[N[{e^2-power, constantPart, p/2, -2p power} /.
    {e->3, delta->205092896617799/10^14},17]];
End[];
EndPackage[];
If[AllTrue[Flatten[NeutralSectorChecks`Charged`Private`residuals], TrueQ[# == 0]&], True, $Failed]
