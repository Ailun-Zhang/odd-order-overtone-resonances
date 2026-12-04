(* Cross source of a polar 220 and an arbitrary free Schwarzschild
   master from Bucciotti et al., EEE and EOE. The second angular frequency
   q is left symbolic for time-domain differential-operator evaluation. *)
SetDirectory[DirectoryName[$InputFileName]];
ClearAll["Global`*"];
l1=2; M=1; JS=ThreeJSymbol;
w0=(37367168441804184-8896231568893569 I)/10^17;
pair[z_]:=N[{Re[z],Im[z]},17];
ratioForm[e_]:=Module[{rr,dd,yy,qq,nn,cy,cq,ls,ts,scale},
 rr=Cancel[Together[e]];
 dd=Denominator[rr]; nn=Numerator[rr];
 cy=Select[CoefficientList[dd,q],#=!=0&];
 yy=Fold[PolynomialGCD,First[cy],Rest[cy]];
 qq=Cancel[dd/yy];
 If[!FreeQ[qq,y],Print["nonseparable denominator ",Factor[dd]];Abort[]];
 ls=CoefficientList[yy,y];ts=CoefficientList[qq,q];
 scale=Max[Abs[N[ls,25]]];
 <|"spatial_den"->(pair /@ (ls/scale)),
   "spatial_den_sigma"->(pair /@ (CoefficientList[yy/.y->1-sigma,sigma]/scale)),
   "time_den"->(pair /@ (ts/Last[ts])),
   "num"->((pair /@ CoefficientList[#,y])& /@ (CoefficientList[nn,q]/(scale Last[ts]))),
   "num_sigma"->((pair /@ CoefficientList[#/.y->1-sigma,sigma])&
       /@ (CoefficientList[nn,q]/(scale Last[ts]))),
   "time_den_factor"->ToString[Factor[qq/Last[ts]],InputForm]|>
];
Do[
 Block[{l=2,l2=spec[[1]],m2=spec[[2]],m1=2-spec[[2]],m=2,
        \[Omega]1=If[spec[[2]]==4,-Conjugate[w0],w0],\[Omega]2=q},
  Print["reducing ",spec];
  odd=OddQ[l2];
  Get[If[odd,"../../../external_data/quadratic/SourceEOE.wl","../../../external_data/quadratic/SourceEEE.wl"]];
  Get["../../../external_data/quadratic/AsymptoticRelations.wl"];
  ang=(-1)^m ThreeJSymbol[{l,-m},{l1,m1},{l2,m2}];
  g=y(1-y)^2/2;b=1-2(1-y)^2;
  op=If[odd,SourceEOE,SourceEEE]/.{Cot[\[Theta]]^2->cost2/(1-cost2),
       Csc[\[Theta]]^2->1/(1-cost2),Cos[2 \[Theta]]->2cost2-1};
  second=If[odd,\[Psi]1l2o,\[Psi]1l2e];
  proj=op/.{Derivative[1][\[Psi]1l1e][r]->(g d1+I \[Omega]1 b u1)/y,
   Derivative[1][second][r]->(g d2+I q b u2)/y,
   \[Psi]1l1e[r]->u1,second[r]->u2};
  coeffs=Table[ratioForm[(2 proj/g/.r->2/(1-y))/.{u1->KroneckerDelta[i,0],d1->KroneckerDelta[i,1],
             u2->KroneckerDelta[j,0],d2->KroneckerDelta[j,1]}],{i,0,1},{j,0,1}];
  ratio=ang If[odd,REOE,REEE]/.NUMERIC->amp/ang;
  t0=ratioForm[ratio/.amp->0];
  t1=Simplify[Coefficient[ratio,amp]];
  Print["denominators ",(#["time_den_factor"]& /@Flatten[coeffs,1])," TT ",t0["time_den_factor"]," tt1 ",t1];
  Export[FileNameJoin[{"..","data","causal_cascade_coeffs_"<>ToString[l2]<>ToString[m2]<>".json"}],
   <|"terms"->Flatten[coeffs,1],"tt0"->t0,"tt1"->pair[t1]|>,"RawJSON"];
 ],{spec,{{4,4},{2,0},{3,0},{4,0}}}];
