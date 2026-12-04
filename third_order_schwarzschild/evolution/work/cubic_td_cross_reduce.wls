(* Reduce the authors' gravitational source to four bilinear coefficients multiplying
   Leaver-regular parent masters or their derivatives with respect to y=1-2/r. *)
SetDirectory[DirectoryName[$InputFileName]];
ClearAll["Global`*"];
l1 = 2; l2 = 4; m2 = 4; M = 1;
wplus = (37367168441804184 - 8896231568893569 I)/10^17;
JS = ThreeJSymbol;
numberString[a_] := ToString[N[a,45], InputForm];
pair[a_] := numberString /@ {Re[a],Im[a]};
rationals[expr_] := Module[{rat=Cancel[Together[expr]], num, den},
  num=Numerator[rat]; den=Denominator[rat];
  <|"num"->(pair /@ CoefficientList[num,y]), "den"->(pair /@ CoefficientList[den,y]),
    "poles"->ToString[Factor[den], InputForm]|>
];
Do[
  Block[{l=spec[[1]],m1=spec[[2]],m=4+spec[[2]],
    \[Omega]1=If[spec[[2]]==2,wplus,-Conjugate[wplus]],\[Omega]2=(8091783775322391-941639609889232 I)/10^16},
   Print["channel ", spec];
   Get[FileNameJoin[{"cubic_tensor","../../../external_data/quadratic", If[OddQ[l],"SourceEEO.wl","SourceEEE.wl"]}]];
   Get[FileNameJoin[{"cubic_tensor","../../../external_data/quadratic","AsymptoticRelations.wl"}]];
   angular=(-1)^m ThreeJSymbol[{l,-m},{l1,m1},{l2,m2}];
   symFactor=1;
   sig=If[OddQ[l],SourceEEO,SourceEEE];
   (* Sources below include the physical m projection and parent symmetry factor. *)
   g = y(1-y)^2/2; b=1-2(1-y)^2;
   coeffs=Table[
     e=sig /. {
       Derivative[1][\[Psi]1l1e][r]->(g d1 + I \[Omega]1 b u1)/y,
       Derivative[1][\[Psi]1l2e][r]->(g d2 + I \[Omega]2 b u2)/y,
       \[Psi]1l1e[r]->u1, \[Psi]1l2e[r]->u2
     } /. {u1->KroneckerDelta[i,0],d1->KroneckerDelta[i,1],
           u2->KroneckerDelta[j,0],d2->KroneckerDelta[j,1]};
     rat=Together[e]/(g symFactor) /. r->2/(1-y);
     rationals[rat],{i,0,1},{j,0,1}];
   ratio=If[OddQ[l],REEO,REEE] angular/symFactor /. NUMERIC -> (amp symFactor/angular);
   Export[FileNameJoin[{"..","data","cubic_td_cross_"<>ToString[l]<>ToString[m]<>".json"}],
    <|"coeffs"->Flatten[coeffs,1],"tt0"->pair[ratio/.amp->0],"tt1"->pair[Coefficient[ratio,amp]],"ang"->pair[angular]|>,"RawJSON"];
   Print["done ", spec," ",N[{(ratio/.amp->0),Coefficient[ratio,amp]}]];
 ],{spec,{{2,-2},{6,2}}}];
