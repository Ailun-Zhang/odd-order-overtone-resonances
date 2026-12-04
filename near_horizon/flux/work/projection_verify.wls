(* Limits use real U,V,x, positive extremality parameter, and -1 < c < 1.
   The full fixed-coordinate Kerr metric is reconstructed from these blocks. *)
BeginPackage["SelfDetuningProjectionChecks`"];
Begin["`Private`"];
ClearAll["SelfDetuningProjectionChecks`Private`*"];
mass = 1 + eps u;
instGap = eps (1 + v);
spin = mass Sqrt[1 - instGap^2];
rad = 1 + eps x;
sig = rad^2 + spin^2 c^2;
del = (rad - mass)^2 - mass^2 instGap^2;
calA = (rad^2 + spin^2)^2 - spin^2 del (1 - c^2);
drag = 2 mass spin rad/calA;
warp = 1 + c^2;
radius2 = 4 (1 - c^2)/warp^2;
kap = eps/(2 (1 + eps));
om = Sqrt[1 - eps^2]/(2 (1 + eps));
at0[expr_] := Simplify[expr /. eps -> 0];
blocks = {
  at0[4 (1 + eps)^2 ((x-u)^2-mass^2 (1+v)^2) sig/calA]
    - warp ((x-u)^2-(1+v)^2),
  at0[D[2 (1+eps) (om-drag), eps]] - (x-1),
  at0[calA (1-c^2)/sig] - warp radius2,
  at0[2 (1+eps) (1-om spin (1-c^2))] - warp,
  at0[-eps spin (1-c^2)], at0[sig] - warp};

coords = {t,x,th,ph};
fiber = {x-1,0,0,1};
base = {{1-x^2,1,0,0},{1,0,0,0},{0,0,1,0},{0,0,0,0}};
g = w[th] (base + l2[th] Outer[Times,fiber,fiber]);
lt[vec_] := Table[Sum[vec[[j]] D[g[[i,k]],coords[[j]]] +
     g[[j,k]] D[vec[[j]],coords[[i]]] + g[[i,j]] D[vec[[j]],coords[[k]]],
    {j,4}], {i,4},{k,4}];
unit = Normal[SparseArray[{{1,1}->w[th]},{4,4}]];
clock[h_] := {h,-x D[h,t]-D[h,{t,2}],0,h+D[h,t]};
shift = {0,-u Exp[-t],0,-u Exp[-t]};
h = -(v-u) t Exp[-t]/2;
metricResidual = lt[shift] + lt[clock[h]] - 2 (u x+v) Exp[-t] unit;

(* Conjugation from the frozen Boyer-Lindquist to the regular Teukolsky
   variable for arbitrary spin weight, followed by the radial pole check. *)
logDerivative = (sw gg'[x]+I kk[x])/gg[x];
blConjugated = (gg[x] (yy''[x] - 2 logDerivative yy'[x]
               + (logDerivative^2-D[logDerivative,x]) yy[x])
               + (sw+1) gg'[x] (yy'[x]-logDerivative yy[x])
               + ((kk[x]^2-I sw gg'[x] kk[x])/gg[x]+potential) yy[x]);
ingoingForm = (gg[x] yy''[x]+((1-sw)gg'[x]-2I kk[x]) yy'[x]
               +(potential-sw gg''[x]-I kk'[x]) yy[x]);
conjugation = Simplify[blConjugated-ingoingForm];
ap = p-sw-I m;
nu0 = m-I p;
sep = m^2+p (p-1)-sw (sw+1);
parent = (x+1)^(-ap);
child = parent (1-ap/(p (x+1)));
radOp[f_] := ((x^2-1) D[f,{x,2}]
              +(2 (1-sw) x-2 I (nu0+I zeta+m (x-1))) D[f,x]
              +(-2 sw+I (2 sw-1) m-sep) f);
inh = 2 (u x+v) D[parent,{x,2}] + 2 (1-sw) u D[parent,x];
ans = parent (-(v-u) (p+ap zeta/(x+1))/(zeta (zeta+1)) - u (ap+sw)/zeta);
spinResidual = Simplify[(radOp[ans]-inh)/parent, Assumptions->x>1];
spinPole = Simplify[(Cancel[(zeta+1) ans]/.zeta->-1)/parent
                    - p (v-u) child/parent, Assumptions->x>1 && p!=0];
spinChild = Simplify[(radOp[child]/.zeta->-1)/parent,Assumptions->x>1 && p!=0];

response = (Exp[(s0-rate)t]-Exp[s1 t])/(s0-rate-s1);
drive = FullSimplify[D[response,t]-s1 response-Exp[(s0-rate)t]];
(* Set h=s0-rate-s1. The difference quotient at h=0 is precisely the
   first Taylor coefficient of its entire numerator. *)
resonance = SeriesCoefficient[Exp[(s1+dh)t]-Exp[s1 t],{dh,0,1}] - t Exp[s1 t];
freqResponse = -I (b0 t + bd (1-Exp[-rate t])/rate);
phaseCheck = Simplify[D[freqResponse,t]+I (b0+bd Exp[-rate t])];
checks = Simplify[Flatten[{blocks,metricResidual,conjugation,spinResidual,spinPole,spinChild,
                           drive,resonance,phaseCheck}],
                  Assumptions->-1<c<1 && rate!=0];
passed = And@@(TrueQ[#==0]& /@ checks);
Print["zero residuals: ",Count[checks,0],"/",Length[checks]];
End[];
EndPackage[];
SelfDetuningProjectionChecks`Private`passed
