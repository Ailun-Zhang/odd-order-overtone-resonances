(* Equatorial Kerr action with M=1 and positive real orbit radius. *)
Module[{rad, aa, uu, rr, xx, dd, ff, vv, hh, jj, gg, cc, f, order,
        cs1, cs2, cs3, gg0, b2, b3, radialCheck, schw, expected, checks},
  Block[{$Assumptions = 1 < rad <= 3},
    aa = (3 - rad) Sqrt[rad]/2;
    uu = 2/(Sqrt[rad] (rad + 3));
    rr = rad (1 + xx);
    dd = rr^2 - 2 rr + aa^2;
    ff = ((rr^2 + aa^2) vv - aa)^2 - dd (1 - aa vv)^2;
    hh = Factor[D[ff, vv] /. vv -> uu];
    jj = Factor[D[ff, {vv, 2}]/2];
    gg = uu rad Sqrt[(1 + xx) (3 + xx)];
    cc[f_, order_] := Factor[SeriesCoefficient[f, {xx, 0, order}]];
    cs1 = cc[hh/(2 gg dd), 0];
    cs2 = Factor[cc[jj/(2 gg dd), 0] - cc[hh^2/(8 gg^3 dd), 2]/rad^2];
    cs3 = Factor[-cc[hh jj/(4 gg^3 dd), 2]/rad^2 +
                  cc[hh^3/(16 gg^5 dd), 4]/rad^4];
    gg0 = Factor[1/cs1];
    b2 = Factor[cs2/cs1^3];
    b3 = Factor[(2 cs2^2 - cs1 cs3)/cs1^5];
    radialCheck = FullSimplify[(ff /. vv -> uu) - uu^2 rr (rr - rad)^2 (rr + 2 rad)];
    schw = FullSimplify[Sqrt[27] {gg0, b2, b3} /. rad -> 3];
    Print["factorization residual = ", radialCheck, ", Schwarzschild = ", schw];
    Print["{Gamma,B,C} = ", InputForm[{gg0,b2,b3}]];
    expected = {Sqrt[3] (rad-1)/(rad (rad+3)),
      -5 (rad-1)^3/(96 rad^(5/2)),
      5 (rad-1)^4 (33-310rad+37rad^2)/(27648 Sqrt[3] rad^4)};
    checks = {radialCheck === 0, schw === {1, -5/36, -235/3888},
              FullSimplify[{gg0,b2,b3} - expected] === {0,0,0}};
    Print["Checks = ", checks];
    If[And @@ checks, {radialCheck, schw, checks},
       Failure["EikonalVerification", <|"Checks" -> checks|>]]
  ]
]
