Get["p4_lib.wl"];
xv = SetPrecision[7, prec]; tv = SetPrecision[0.83, prec];
Do[
  sv = s0V + I dnu;
  {r0, r1} = R1vals[xv, sv];
  (* ODE residual check for R1 *)
  e = R1sym[xx, sv]; fx = (mV^2 (xx^2 - 1) + 8 (xx^2 - 1 - 4 sv xx) - 4 I mV (3 xx^2 - 8 xx + 5))/(4 (xx^2 - 1));
  res = N[((xx^2 - 1) D[e, {xx, 2}] - 2 (sv + xx + I mV (xx - 1)) D[e, xx] - (fx + AaV - mV^2 - 2) e) /. xx -> xv, prec];
  Print["dnu=", dnu, "  R1 ODE residual/|R1| = ", N[Abs[res/r0], 5]];
  t0 = AbsoluteTime[];
  dA = fieldData[fA[xv, tv, sv, r0, r1, S1f[tv], S1pf[tv]], sv, 2];
  dB = fieldData[fB[xv, tv, Conjugate[sv], Conjugate[r0], Conjugate[r1], S1f[Pi - tv], -S1pf[Pi - tv]], Conjugate[sv], -2];
  dBc = Conjugate /@ dB;
  bgd = bg[xv, tv];
  Print["  field eval time ", AbsoluteTime[] - t0];
  t0 = AbsoluteTime[];
  RicA = linRicci[bgd, dA]; RicB = linRicci[bgd, dB];
  Print["  max|Ricci1[A]| = ", N[Max[Abs[Flatten[RicA]]], 5], "  max|Ricci1[B]| = ", N[Max[Abs[Flatten[RicB]]], 5], "  |h_A| ~ ", N[Max[Abs[Flatten[dA[[1]]]]], 5], "   time ", AbsoluteTime[] - t0];
  RA = linRiemannLower[bgd, dA]; RB = linRiemannLower[bgd, dB]; RBc = linRiemannLower[bgd, dBc];
  nv = N[nu /. {x -> xv, th -> tv}, prec]; mv = N[mu /. {x -> xv, th -> tv}, prec]; mbv = Conjugate[mv]; lv = N[lu /. {x -> xv, th -> tv}, prec];
  Print["  A: psi0=", N[weyl[RA, lv, mv, lv, mv], 6], " psi0'=", N[weyl[RA, lv, mbv, lv, mbv], 6], " psi4=", N[weyl[RA, nv, mbv, nv, mbv], 6], " psi4'=", N[weyl[RA, nv, mv, nv, mv], 6]];
  Print["  Bbar: psi0=", N[weyl[RBc, lv, mv, lv, mv], 6], " psi0'=", N[weyl[RBc, lv, mbv, lv, mbv], 6], " psi4=", N[weyl[RBc, nv, mbv, nv, mbv], 6], " psi4'=", N[weyl[RBc, nv, mv, nv, mv], 6]];
  t0 = AbsoluteTime[];
  Sm = source[bgd, dA, Conjugate /@ dA];
  Print["  source time ", AbsoluteTime[] - t0, "   max|Im S| / max|S| = ", N[Max[Abs[Im[Flatten[Sm]]]]/Max[Abs[Flatten[Sm]]], 5]],
  {dnu, {0, 1/10}}];
