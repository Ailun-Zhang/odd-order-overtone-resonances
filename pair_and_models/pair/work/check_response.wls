(* w is complex with negative imaginary part physically. t is real and t>=0;
   d=I (Omega-w), k=-2 Im[w]>0, b!=0. No conjugation acts on d in the ODE. *)
Module[{t,w,d,x,b,n,r,k,u,v,h,gram,rhs},
 u=Exp[-I w t]; v=u Exp[-d t]; h=u (1-Exp[-d t])/d;
 gram={{1/k,1/k^2},{1/k^2,2/k^3}}; rhs={1/(k+d),1/(k+d)^2};
 Print[{
  FullSimplify[(D[h,t]+I w h)==v, Assumptions->d!=0],
  FullSimplify[SeriesCoefficient[h,{d,0,0}]==t u],
  FullSimplify[b u+n h+r v==(b+r)u+(n-d r)h, Assumptions->d!=0],
  FullSimplify[SeriesCoefficient[b Exp[-I(w+x I n/b)t],{x,0,1}]==n t u, Assumptions->b!=0],
  FullSimplify[Last[LinearSolve[gram,rhs]]==-d k^2/(k+d)^2, Assumptions->{k>0,k+d!=0}],
  RootReduce[Sqrt[(1+1/Sqrt[2])/(1-1/Sqrt[2])]-1-Sqrt[2]]===0}]]
