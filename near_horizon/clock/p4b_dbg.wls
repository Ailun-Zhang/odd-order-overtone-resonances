Get["p4_lib.wl"];
xv = SetPrecision[7, prec]; tv = SetPrecision[83/100, prec]; sv = s0V;
Print["prec AaV, deltaV, coef1: ", Precision /@ {AaV, deltaV, coefV[[1]], coefV[[-1]]}];
{r0, r1} = R1vals[xv, sv];
Print["prec r0, r1, S1, S1p: ", Precision /@ {r0, r1, S1f[tv], S1pf[tv]}];
dat = fA[xv, tv, sv, r0, r1, S1f[tv], S1pf[tv]];
Print["prec of a entries: ", Min[Precision /@ Flatten[dat[[1]]]], "  aXX: ", Min[Precision /@ Flatten[dat[[4]]]]];
Print["a[[1,1]] = ", dat[[1, 1, 1]]];
(* try with exact rational inputs replaced by high precision *)
dat2 = fA[xv, tv, SetPrecision[sv, 60], SetPrecision[r0, 60], SetPrecision[r1, 60], SetPrecision[S1f[tv], 60], SetPrecision[S1pf[tv], 60]];
Print["with 60-digit inputs: min prec a: ", Min[Precision /@ Flatten[dat2[[1]]]]];
