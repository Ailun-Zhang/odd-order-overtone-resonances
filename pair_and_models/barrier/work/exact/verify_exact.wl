(* Independent exact algebra for the source amplitude and the residue.
   Run with wolframscript -file work/exact/verify_exact.wl. *)
ClearAll[r, y, z, k, n, sn, diag, spatial, free, a, b, c2, checks];
sn[n_] := -(n+1/2)-I r;
diag[k_, z_] := (z+k+1/2)^2 + r^2;
spatial[f_, z_] := Expand[(z^2+z+r^2+1/4)f + (2y z+2y)D[f,y]
                           - (1-y^2)D[f,{y,2}]];
free[u_, v_, s_] := (v-Conjugate[s]u)/(s-Conjugate[s]);
c2 = 2/diag[0,sn[2]];
b = FullSimplify[free[-1,0,sn[2]], r>0];
a = FullSimplify[free[1-2 Re[b c2],-2 Re[sn[2]b c2],sn[0]], r>0];
checks = FullSimplify[ComplexExpand[{
  spatial[1,sn[0]], spatial[y,sn[1]], spatial[y^2+c2,sn[2]],
  (D[diag[1,z],z]/.z->sn[1])+2I r,
  2 Re[a+b(y^2+c2)]-1+y^2, 2 Re[sn[0]a+sn[2]b(y^2+c2)]
}], r>0 && Element[y,Reals]];
Print["operator, residue and data residuals = ", checks];
Print["fundamental and right-hand secular amplitudes = ",
      N[{a,3 Abs[a]^2 a/(-2I r)}/.r->21/10,18]];
If[checks =!= ConstantArray[0,6], Exit[1]];
