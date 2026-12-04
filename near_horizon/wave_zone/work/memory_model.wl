(* Retarded linear gravitational field of radial null stress on Minkowski.
   Normalize the separated angular projection of its source to F r^2 exp(i w r).
   M=0, s=-2; lambda=(L-1)(L+2), L>=2. *)
SetEnvironment[{"OPENBLAS_NUM_THREADS"->"1","OMP_NUM_THREADS"->"1","MKL_NUM_THREADS"->"1"}];
Module[{lam,ell,r,w,op,fn,wave,aa,bb,eq,f0,coeff,ratio},
lam=(ell-1)(ell+2);
op[fn_]:=r^2 D[fn,{r,2}]-2r D[fn,r]+(w^2 r^2-4 I w r-lam)fn;
wave=Exp[I w r]*(aa r^2+bb r^3);
eq=CoefficientList[Expand[Exp[-I w r]*op[wave]-f0 r^2],r];
coeff=First[Solve[Thread[eq==0],{aa,bb}]];
ratio=Factor[bb/aa/.coeff];
<|"coefficients"->coeff,"residual"->Factor[Exp[-I w r]*op[wave/.coeff]-f0 r^2],
  "wave/static ratio"->ratio*r,"scaled strain r*h as inferred from psi4"->Factor[2 bb/w^2/.coeff]|>]
