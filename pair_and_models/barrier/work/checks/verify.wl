(* Run as wolframscript -file work/checks/verify.wl, or Get this file in a kernel. *)
Begin["ResonanceChecks`"];
ClearAll["ResonanceChecks`*"];
sMode[n_] := -n - 1/2 - I r;
v0 = r^2 + 1/4;
op[f_, s_] := -(1-y^2) D[f,{y,2}] + 2 (1+s) y D[f,y] + (s^2+s+v0) f;
q[n_] := Sum[Pochhammer[-n,k] Pochhammer[-n-2 I r,k] ((1-y)/2)^k/
                (Pochhammer[1+sMode[n],k] k!), {k,0,n}];
modeChecks = Table[With[{p=Expand[q[n]]}, Together /@
                  {op[p,sMode[n]], (p /. y -> -y) - (-1)^n p,
                    (p /. y -> 1)-1}], {n,0,5}];
hyperCoefficientCheck = Expand[(k+s+1/2+I r)(k+s+1/2-I r)-
                             (k(k-1)+2(1+s)k+s(s+1)+v0)];
s0 = sMode[0]; s1 = sMode[1];
freqCheck = FullSimplify[2 s0+Conjugate[s0]-s1, r>0];
pairCheck = FullSimplify[FunctionExpand[Beta[3/2,s]/Beta[3/2,1+s]] -
                         (s+3/2)/s, s>0];
forceCheck = Together[(s1+3/2)/(s1 (2s1+3))-1/(2s1)];
angular = Integrate[2 Pi (Sqrt[5/(4 Pi)] LegendreP[2,z])^4,{z,-1,1}];
pr = z^2 (1-z); h = 1/z-Log[z]-Log[1-z]; hx = 1-2z^2;
schwChecks = Together /@ {-pr D[h,z]-hx, (1-hx^2)/pr-4(1+z)};
(* Independent check on the continued Jost denominator and its derivative. *)
rr = 21/10;
j[w_] := 2w Gamma[1+w]Gamma[w]/(Gamma[w+1/2+I rr]Gamma[w+1/2-I rr]);
jprime[n_] := With[{sn=sMode[n]/.r->rr}, 
    2 sn Gamma[1+sn]Gamma[sn] (-1)^n n!/Gamma[-n-2I rr]];
jNumerical = Table[With[{w=sMode[n]/.r->rr, eps=10^-26},
    Abs[(j[N[w+eps,90]]-j[N[w-eps,90]])/(2eps jprime[n])-1]//N], {n,0,3}];
jost[w_,x_] := (2 Cosh[x])^(-w) Hypergeometric2F1[
            w+1/2+I rr,w+1/2-I rr,1+w,(1-Tanh[x])/2];
spatialChecks = Table[With[{w=N[ww,70], dh=10^-21, x=1/3},
     Abs[((jost[w,-x-dh]-jost[w,-x+dh]) jost[w,x] -
       jost[w,-x](jost[w,x+dh]-jost[w,x-dh]))/(2dh j[w])-1] // N],
     {ww,{1/2+I/3,-5/4+2 I/3}}];
bilinearChecks = Table[With[{w=sMode[n]/.r->rr, poly=Expand[q[n]/.r->rr]},
    With[{pair=Expand[poly*((2w+1)*poly+2y D[poly,y])]},
    Abs[N[Sum[Coefficient[pair,y,2k] Beta[k+1/2,w+1],{k,0,n}],75]/
      N[(-1)^n 2^(2w) jprime[n],65]-1]]],{n,0,4}];
pol = Sum[aa[k] (1-z)^k,{k,0,8}];
rwOp = -pr D[pol,{z,2}]-(D[pr,z]+2s hx)D[pol,z]+
                    (4(1+z)s^2+4z s+6+z)pol;
rwChecks = Table[Expand[Coefficient[Expand[rwOp/.z->1-v],v,k] -
     (-(k+1)(k+1+2s)aa[k+1]+(2k(k-1)+(4+8s)k+8s^2+4s+7)aa[k]-
       (k+2s)^2 If[k==0,0,aa[k-1]])],{k,0,7}];
fraction[u_?NumericQ, depth_] := Module[{den=0, beta},
    Do[beta=2k(k-1)+(4+8u)k+8u^2+4u+7;
       den=beta-den; If[k>0,den=k(k+2u)^3/den],{k,depth,0,-1}];den];
(* Guard digits cover significance loss during repeated backward subtractions.
   Two initial approximations use the secant method without numerical derivatives. *)
omegaCF = Table[I (u /. FindRoot[fraction[u,depth]==0,
          {u,N[guess,260],N[guess+1/10000,260]},
          WorkingPrecision->260,PrecisionGoal->35,AccuracyGoal->35]),
          {depth,{170,320}},{guess,{(-194-967I)/1000,(-591-928I)/1000}}];
result = <|"QNMResidualParityEndpoint"->modeChecks,"GeneralHypergeometricCoefficient"->hyperCoefficientCheck,
  "CubicExponentResidual"->freqCheck,"BetaRatioResidual"->pairCheck,
  "DerivativeForceResidual"->forceCheck,"SchwarzschildAngularFactor"->angular,
  "SchwarzschildHeightResiduals"->schwChecks,"JPrimeRelativeErrors"->jNumerical,
  "JostWronskianRelativeErrors"->spatialChecks,"BilinearVsJost"->bilinearChecks,
  "SchwarzschildRecurrenceResiduals"->rwChecks,
  "SchwarzschildOmegaAtDepth320"->N[Last[omegaCF],20],
  "SchwarzschildDepthDrift"->N[Abs[Subtract@@omegaCF],3]|>;
Print[InputForm[result]];
With[{out=result},End[];out]
