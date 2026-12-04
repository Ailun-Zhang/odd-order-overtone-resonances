(* Lorentzian classical JT in ingoing EF coordinates. Assume r>k>0, real v,delta,
   amplitude squared A2>=0, Phi_r>0. Positive x=r+k fixes the log branch. *)
BeginPackage["NeutralSectorChecks`JT`"];
Begin["`Private`"];
ClearAll["NeutralSectorChecks`JT`Private`*"];
p = 1/2 - I delta;
x = r + k;
metric = {{-(r^2-k^2),1},{1,0}};
inverse = Inverse[metric];
coords = {v,r};
symbols[a_,b_,c_] := Sum[inverse[[a,j]] (
  D[metric[[j,b]],coords[[c]]] + D[metric[[j,c]],coords[[b]]] -
  D[metric[[b,c]],coords[[j]]])/2,{j,2}];
hessian[h_,a_,b_] := D[h,coords[[a]],coords[[b]]] -
  Sum[symbols[j,a,b] D[h,coords[[j]]],{j,2}];
density = A2 Exp[-k v]/x;
gradLog = {-k p,-p/x};
gradLogStar = {-k(1-p),-(1-p)/x};
mass2 = p(p-1);
stress = Table[density (gradLog[[a]] gradLogStar[[b]]+
  gradLogStar[[a]] gradLog[[b]]-
  metric[[a,b]](gradLog.inverse.gradLogStar+mass2)),{a,2},{b,2}];
trace = Tr[inverse.stress];
phi = -8 Pi g p(1-p) density;
tensorCheck = Table[Factor[hessian[phi,a,b]-metric[[a,b]]phi+
  8 Pi g (stress[[a,b]]-metric[[a,b]]trace)],{a,2},{b,2}];
f = r^2-k^2;
radial[w_,profile_] := D[f D[profile,r],r]-2k w D[profile,r]-mass2 profile;
resonant = r/x x^-p;
neutralWeight = Exp[k v](D[density,v]/k-x D[density,r]);
assumptions = r>k>0 && Element[{delta,v},Reals];
frozenKG = FullSimplify[{
  radial[p,x^-p],
  radial[p+1,x^(-p-1)] - 2p x^(-p-1),
  radial[p+1,resonant],
  neutralWeight},assumptions];
sch[j_] := D[j,{v,3}]/D[j,v] - 3 (D[j,{v,2}]/D[j,v])^2/2;
clock = v+a u[v];
linearMass = Factor[D[k^2 D[clock,v]^2-2 sch[clock],a]/.a->0];
clockCheck = Factor[linearMass -
  2(k^2 D[u[v],v]-D[u[v],{v,3}])];
eta = P v Exp[-k v]/(2cap k^3);
fluxCheck = Factor[(linearMass/.u->Function[{v},Evaluate[eta]])+
  2P Exp[-k v]/(cap k)];
u1 = Exp[-k p v]x^-p;
u3 = u1 p P Exp[-k v]/(2cap k^3) ((r-2k)/x-2k v r/x);
wave[h_] := D[f D[h,r],r]+2D[h,v,r]-mass2 h;
fullKGCheck = FullSimplify[wave[u3] + (2P Exp[-k v]/(cap k))D[u1,{r,2}],
  assumptions];
residuals = {tensorCheck,frozenKG,clockCheck,fluxCheck,fullKGCheck};
Print[residuals];
End[];
EndPackage[];
If[AllTrue[Flatten[NeutralSectorChecks`JT`Private`residuals], TrueQ[# == 0]&], True, $Failed]
