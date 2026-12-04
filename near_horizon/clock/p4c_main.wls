(* P4c: mouth V_w-flux of the gravitational m=0 source for the outgoing (2,2) branch at s = s0 + i dnu *)
Get["p4_lib.wl"];
(* parameters nG, xlist, epsd, outf set by driver *)

grd = NIntegrate`GaussRuleData[nG, prec]; uN = 2 grd[[1]] - 1; wN = 2 grd[[2]];
legs[xv_, tv_] := N[{lu, nu, mu} /. {x -> xv, th -> tv}, prec];
mixture[xv_, tv_, sv_, r0_, r1_] := Module[{dA, dB, dBc, bgd, RA, RBc, lv, nv, mv},
   dA = fieldData[fA[xv, tv, sv, r0, r1, S1f[tv], S1pf[tv]], sv, 2];
   dB = fieldData[fB[xv, tv, Conjugate[sv], Conjugate[r0], Conjugate[r1], S1f[Pi - tv], -S1pf[Pi - tv]], Conjugate[sv], -2];
   dBc = Conjugate /@ dB; bgd = bg[xv, tv];
   {lv, nv, mv} = legs[xv, tv];
   RA = linRiemannLower[bgd, dA]; RBc = linRiemannLower[bgd, dBc];
   -weyl[RA, nv, mv, nv, mv]/weyl[RBc, nv, mv, nv, mv]];
str = OpenWrite[outf];
WriteString[str, "nG=", nG, " epsd=", N[epsd], "\n"];
Do[
  xv = SetPrecision[xxv, prec];
  Do[
    sv = s0V + I dnu; w = 2 Re[sv];
    {r0, r1} = R1vals[xv, sv];
    b1 = mixture[xv, SetPrecision[7/10, prec], sv, r0, r1]; b2 = mixture[xv, SetPrecision[23/10, prec], sv, r0, r1];
    V = {1, -w (xv + w), 0, 1 + w};
    acc = {0, 0, 0, 0};   (* A-Abar, Bbar-B, cross S(A,B), phys *)
    Do[
      tv = ArcCos[uN[[k]]];
      dA = fieldData[fA[xv, tv, sv, r0, r1, S1f[tv], S1pf[tv]], sv, 2];
      dB = fieldData[fB[xv, tv, Conjugate[sv], Conjugate[r0], Conjugate[r1], S1f[Pi - tv], -S1pf[Pi - tv]], Conjugate[sv], -2];
      dBc = Conjugate /@ dB; bgd = bg[xv, tv]; gi0n = Inverse[bgd[[1]]];
      SAA = source[bgd, dA, Conjugate /@ dA];
      SBB = source[bgd, dBc, dB];
      SAB = source[bgd, dA, dB];
      Sph = SAA + Conjugate[b1] SAB + b1 Conjugate[SAB] + Abs[b1]^2 SBB;
      sqg = (3 + Cos[2 tv]) Sin[tv];
      fl[Sx_] := sqg Sum[gi0n[[2, a]] Sx[[a, nn]] V[[nn]], {a, 4}, {nn, 4}]/Sin[tv];
      acc += wN[[k]] {fl[SAA], fl[SBB], fl[SAB], fl[Sph]},
      {k, 1, nG}];
    flux = 2 Pi acc;
    dval = -(2/w) flux;
    WriteString[str, "x=", N[xv, 6], " dnu=", N[dnu, 6], " beta(th=.7)=", N[b1, 16], " beta(th=2.3)=", N[b2, 16],
      " d[AA,BB,AB,phys]=", ToString[N[dval, 22], InputForm], "\n"];
    Print["done x=", N[xv, 4], " dnu=", N[dnu, 4]],
    {dnu, {0, epsd, -epsd, I epsd, -I epsd}}],
  {xxv, xlist}];
Close[str];
