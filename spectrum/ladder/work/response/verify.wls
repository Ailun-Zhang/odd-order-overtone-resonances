(* Retarded drive and tangent projections in dimensionless remnant units. *)
Module[{g,c,h,b,k,kc,d,s,gram,rhs,co,vv,dd,res,gfit,best,checks},
  k=2 g; kc=2 c; d=c-g+I h; s=g+c+I h;
  gram={{1/k,1/k^2},{1/k^2,2/k^3}};
  rhs={1/s,1/s^2};
  co=Inverse[gram].rhs;
  vv=1/kc;
  dd=(vv+1/k-2 Re[1/s])/Abs[d]^2;
  res=FullSimplify[
    {co=={1-(d/s)^2,-k^2 d/s^2},
     (vv-Conjugate[rhs].co)/vv==Abs[d/s]^4,
     dd==(k+kc)/(k kc Abs[s]^2),
     (vv-k Abs[1/s]^2)/(Abs[d]^2 dd)==k/(k+kc)},
    Assumptions->g>0&&c>0&&Element[h,Reals]&&Abs[d]>0];
  gfit=b/.First[Solve[D[8 g^3 b/(g+b)^4,b]==0,b]];
  best=FullSimplify[8 g^3 gfit/(g+gfit)^4,Assumptions->g>0];
  checks=Join[res,{gfit===g/3,best===27/32}];
  Print[checks];
  If[And @@ checks, checks, Failure["ProjectionVerification", <|"Checks" -> checks|>]]
]
