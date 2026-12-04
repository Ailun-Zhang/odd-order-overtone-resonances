(* 
   Exact extremal Kerr radial checks, M=a=1, x=r-1>0, integer spin s,
   l>=max[Abs[s],Abs[m]], real frequencies, m!=0 in the polynomial test.
   Run: wolframscript -file work/throat/check_radial.wls
   Or use Get[".../work/throat/check_radial.wls"] in the Wolfram Language.
*)
Module[{x, p, s, l, m, om, an, pot, k, lam, rad, ind, sync, d, iroot,
        f, y, pref, ingoing, expected, ratio, rplus, euler, logExpected,
        checks, realSamples, polynomialTest, j, ell, spin, az, regularPoly},
  k = ((1+x)^2+1) om - m;
  lam = an + om^2 - 2 m om;
  pot = (k^2 - 2 I s x k)/x^2 + 4 I s om (1+x) - lam;
  rad[expr_] := x^2 D[expr,{x,2}] + (2s+2) x D[expr,x] + pot expr;
  ind = p (p+2s+1);
  sync = Factor[ind + (Cancel[Together[pot /. om->m/2]] /. x->0)];
  d = (s+1/2)^2 + an - 7m^2/4;
  iroot = FullSimplify[sync /. p->-s-1/2+Sqrt[d]];
  pref = Exp[-I m/x] x^(-2s);
  ingoing = FullSimplify[(rad[pref y[x]] /. om->0)/pref,
                           Assumptions -> x>0 && Element[s,Integers]];
  expected = x^2 y''[x]+((2-2s)x+2 I m)y'[x]-(an+2s)y[x];
  ratio[j_] := (j-l-s)(j+l+1-s);
  rplus = l+s;
  euler[expr_] := x^2 D[expr,{x,2}] + (2-2s)x D[expr,x]
                  - (l(l+1)-s(s+1)+2s) expr;
  logExpected = FullSimplify[
      euler[x^rplus Log[x]]/x^rplus,
      Assumptions-> x>0 && Element[{s,l},Integers]];
  regularPoly[ell_,spin_,az_] := FromDigits[
    Reverse[FoldList[-#1 (#2-ell-spin)(#2+ell+1-spin)/(2 I az (#2+1)) &,
                     1, Range[0,ell+spin-1]]],x];
  realSamples = Flatten[Table[{ell,spin,az},{ell,2,5},{spin,{-2,2}},
                        {az,DeleteCases[Range[-ell,ell],0]}],2];
  polynomialTest[{ell_,spin_,az_}] := Module[{poly = regularPoly[ell,spin,az]},
    {Exponent[poly,x] == ell+spin,
     Expand[x^2 D[poly,{x,2}]+((2-2spin)x+2 I az)D[poly,x]
            -(ell(ell+1)-spin(spin+1)+2spin)poly] == 0}];
  checks = <|
    "synchronous indicial" -> FullSimplify[sync == ind+7m^2/4-an],
    "synchronous root residual" -> (iroot === 0),
    "static m!=0 irregular term" -> (Cancel[(x^2 pot /. om->0)] /. x->0) == m^2,
    "ingoing radial equation" -> FullSimplify[ingoing == expected,x>0],
    "static Euler indicial factor" -> FullSimplify[(j(j+1-2s)
          -(l(l+1)-s(s+1)+2s)) == ratio[j]],
    "axisymmetric log denominator" -> FullSimplify[logExpected == 2l+1],
    "all sample polynomial degrees and residuals" ->
      And@@Flatten[polynomialTest/@realSamples],
    "number of sample polynomials" -> Length[realSamples]|>;
  Print[checks];
  checks
]
