(* P4d: on-ladder mouth fluxes of the physical gravitational source: Phi_H, Phi_phi, L = 2pi int sqrt(-g) x S^x_x, Phi_+ *)
Get["p4_lib.wl"];
nG = 32; grd = NIntegrate`GaussRuleData[nG, prec]; uN = 2 grd[[1]] - 1; wN = 2 grd[[2]];
str = OpenWrite["p4d_out.txt"];
Do[
  xv = SetPrecision[xxv, prec]; sv = s0V;
  {r0, r1} = R1vals[xv, sv];
  b1 = 0.4778857525390530`40 I;
  acc = {0, 0, 0, 0, 0};
  Do[
    tv = ArcCos[uN[[k]]];
    dA = fieldData[fA[xv, tv, sv, r0, r1, S1f[tv], S1pf[tv]], sv, 2];
    bgd = bg[xv, tv]; gi0n = Inverse[bgd[[1]]];
    SAA = source[bgd, dA, Conjugate /@ dA];
    sqg = (3 + Cos[2 tv]) Sin[tv];
    mix = Table[sqg Sum[gi0n[[2, a]] SAA[[a, nn]], {a, 4}]/Sin[tv], {nn, 4}];
    acc += wN[[k]] {mix[[1]], mix[[4]], xv mix[[2]], mix[[1]] - (xv + 1) mix[[2]] + 2 mix[[4]], mix[[2]]},
    {k, 1, nG}];
  fl = 2 Pi acc;
  WriteString[str, "x=", N[xv, 6], "  AA-part: PhiH=", N[Re[fl[[1]]], 15], " PhiPhi=", N[Re[fl[[2]]], 15], " L=", N[Re[fl[[3]]], 15],
     " Phi+(e^-t K+)=", N[Re[fl[[4]]], 6], " oint S^x_x=", N[Re[fl[[5]]], 10], "\n"],
  {xxv, {10, 100, 1000, 10^4}}];
Close[str];
