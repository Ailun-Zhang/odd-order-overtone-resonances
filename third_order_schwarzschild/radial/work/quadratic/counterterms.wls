SetDirectory[DirectoryName[$InputFileName]];
l1=2; l2=2;m1=2; M=1;
wplus=(37367168441804184-8896231568893569 I)/10^17;
JS=ThreeJSymbol;
data=Table[Block[{l=spec[[1]],m2=spec[[2]],m=2+spec[[2]],
  \[Omega]1=wplus,\[Omega]2=If[spec[[2]]==2,wplus,-Conjugate[wplus]]},
  Get["delta_even.wl"];
  delta=Expand[FullSimplify[deltaEven]/If[m2==2,2,1]];
  co={Coefficient[delta,r],Coefficient[delta,r,2]};
  If[FullSimplify[delta-r co[[1]]-r^2 co[[2]]]=!=0,Print["residual not zero", delta];Abort[]];
  {l,m,Re[co[[1]]],Im[co[[1]]],Re[co[[2]]],Im[co[[2]]]}
], {spec,{{2,-2},{4,-2},{4,2}}}];
Export[FileNameJoin[{"..","..","data","quadratic_counterterms.csv"}],
 Prepend[N[data,16],{"l","m","r_re","r_im","r2_re","r2_im"}],"CSV"];
