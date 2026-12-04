(* Independent local test of the lower-index mixed Einstein variation.
   Ricci-normal coordinates at the origin. Quartic-free local polynomial jets
   suffice. The two independent perturbations include off-diagonal entries. *)
SetEnvironment[{"OPENBLAS_NUM_THREADS" -> "1","OMP_NUM_THREADS" -> "1","MKL_NUM_THREADS" -> "1"}];
$HistoryLength=0;
Module[{coords,t,x,y,z,origin,flat,h,alpha,zero,g,subs,at,inv,lo,ric,sc,mixed,lin,
        Hess,dg,rhs,checks},
coords={t,x,y,z}; origin=Thread[coords->0]; flat=DiagonalMatrix[{-1,1,1,1}];
h=Table[With[{i=Min[k,l],j=Max[k,l]},
   1/(i+j)+t (i-2 j)+x (i j+1)+y (i^2-j)+z (2 i+j^2)
   +x z (i-j)+t y (i+j)+y^2 (i+j^2)],{k,4},{l,4}];
alpha=2+3 t-2 x+y+4 z+t x-3 z^2+2 y t;
(* Ordered metric inverse and curvature jets, using variables a,b with
   a^2=b^2=0. No conformal-transformation formula enters this calculation. *)
zero=ConstantArray[0,{4,4}];
g={flat,h,alpha flat,zero};
subs={{0},{0,1},{0,2},{0,1,2,3}};
at[q_]:=q/.origin;
inv=Table[zero,{4}]; inv[[1]]=flat;
Do[inv[[n+1]]=-flat.Sum[at[g[[i+1]]].inv[[BitXor[n,i]+1]],{i,Rest[subs[[n+1]]]}],{n,1,3}];
lo=Table[(D[g[[n+1,j,k]],coords[[i]]]+D[g[[n+1,i,k]],coords[[j]]]-
     D[g[[n+1,i,j]],coords[[k]]])/2,{n,0,3},{k,4},{i,4},{j,4}];
ric=Table[Sum[inv[[i+1,k,l]] (D[lo[[BitXor[n,i]+1,l,a,b]],coords[[k]]]-
       D[lo[[BitXor[n,i]+1,l,a,k]],coords[[b]]] /.origin),
       {i,subs[[n+1]]},{k,4},{l,4}],{n,0,3},{a,4},{b,4}];
(* The all-lower Riemann form gives R_ab=g^kl (d_k Gamma_l,ab -
   d_b Gamma_l,ak + Gamma_j,lb Gamma^j,ak - Gamma_j,lk Gamma^j,ab).
   At mixed order only the two products of first-order connections survive. *)
ric[[4]]+=Table[Sum[flat[[k,k]] flat[[j,j]] at[
   lo[[i,j,k,b]] lo[[5-i,j,a,k]] - lo[[i,j,k,k]] lo[[5-i,j,a,b]]],
   {i,{2,3}},{j,4},{k,4}],{a,4},{b,4}];
sc=Table[Sum[Tr[inv[[i+1]].ric[[BitXor[n,i]+1]]],{i,subs[[n+1]]}],{n,0,3}];
mixed=ric[[4]]-Sum[at[g[[i+1]]] sc[[BitXor[3,i]+1]]/2,{i,subs[[4]]}];
lin[v_]:=Module[{r2},r2=Table[Sum[flat[[i,i]] (D[v[[i,b]],coords[[i]],coords[[a]]]+
   D[v[[i,a]],coords[[i]],coords[[b]]]-D[v[[a,b]],{coords[[i]],2}]-
   D[v[[i,i]],coords[[a]],coords[[b]]])/2,{i,4}],{a,4},{b,4}];
   at[r2-flat Tr[flat.r2]/2]];
Hess=at[Table[D[alpha,coords[[a]],coords[[b]]],{a,4},{b,4}]];
dg=Table[Sum[flat[[c,c]] at[lo[[2,c,a,b]] D[alpha,coords[[c]]]],{c,4}],{a,4},{b,4}];
rhs=dg+at[h] Tr[flat.Hess]-flat (Tr[flat.at[h].flat.Hess]+Tr[flat.dg]);
checks={Max[Abs[mixed+lin[alpha h]-rhs]],Max[Abs[lin[h]]],Max[Abs[mixed]],Max[Abs[rhs]]};
<|"mixed identity max residual"->checks[[1]],"off-shell E(h) max"->checks[[2]],
  "nontrivial G2 max"->checks[[3]],"derivative correction max"->checks[[4]]|>]
