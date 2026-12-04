(* Exact checks for the s=-1,-2 Teukolsky self-interaction.
   y>0 and all powers of a positive real base use the real logarithm.
   The symbolic radial equations hold for generic p, m, s wherever
   their denominators are nonzero. Principal weights set pbar=1-p. *)
Module[{vfun,lambda,freq,kar,potential,logD,reducedOp,cc,bb,q,nratio,pb,
        alpha,logDb,dbar,coord,time,y,az,geo,geomA,fibreB,kv,ell,bd,derv,
        lieMetric,lift,checks,p,m,s,w,k,i,j,sg},
  vfun = y (1 + y);
  lambda = m^2 + p (p - 1) - s (s + 1);
  freq[w_] := m - I w;
  kar[w_] := m y + freq[w]/2;
  potential[w_] := (kar[w]^2 - I s (2 y + 1) kar[w])/vfun + 2 I s m - lambda;
  logD[w_] := (-s - w/2 - I m/2)/y + (-w/2 + I m/2)/(1 + y);
  reducedOp[w_, multiplier_] :=
   (vfun (D[multiplier, {y, 2}] + 2 logD[w] D[multiplier, y]
       + (D[logD[w], y] + logD[w]^2) multiplier)
   + (s + 1) D[vfun, y] (D[multiplier, y] + logD[w] multiplier)
   + potential[w] multiplier);

  cc = -s - p - I m;
  bb = p - s - I m;
  q = p + 1;
  nratio = 1 - 2 p y/cc;
  pb = 1 - p;
  alpha = -s - pb + I m;
  logDb = (-s - pb/2 + I m/2)/y + (-pb/2 - I m/2)/(1 + y);
  (* Frequency and azimuth of the conjugate leg are minus the conjugate
     of the original frequency and minus the original azimuth. *)
  dbar = logDb + I (m y + (m + I pb)/2)/vfun;
  (* Coordinate order {tau, y, phi}, with the polar angle a spectator.
     geomA and fibreB are arbitrary functions of the polar angle here. *)
  coord = {time, y, az};
  geo = geomA (DiagonalMatrix[{-4 vfun, 1/vfun, 0}]
        + fibreB Outer[Times, {2 y, 0, 1}, {2 y, 0, 1}]);
  kv[sign_] := Exp[sign time] {
   -sign D[vfun, y]/(2 Sqrt[vfun]), Sqrt[vfun], -sign y/Sqrt[vfun]};
  ell = {1/(2 vfun), 1, -y/vfun};
  bd[sign_] := Exp[sign time] (D[vfun, y] + sign)/(2 Sqrt[vfun]);
  derv[X_, Y_] := Table[Sum[X[[j]] D[Y[[i]], coord[[j]]], {j, 3}], {i, 3}];
  lieMetric[X_] := Table[Sum[
   X[[k]] D[geo[[i, j]], coord[[k]]] + D[X[[k]], coord[[i]]] geo[[k, j]]
   + D[X[[k]], coord[[j]]] geo[[i, k]], {k, 3}], {i, 3}, {j, 3}];
  lift[sign_, w_] := (vfun logD[w] + I sign (freq[w] D[vfun, y]/2 - m y)
                     + s (D[vfun, y] + sign)/2);
  (* The following residual is thorn[y^-k conjugate(F_p)] divided by
     y^-k conjugate(F_p), minus the predicted (alpha-k)/y. *)
  checks = {
   Factor[Together[reducedOp[w, 1] - (w (w - 1) - p (p - 1))]],
   Factor[Together[reducedOp[q, nratio]]],
   Factor[Together[dbar - k/y - (alpha - k)/y]],
   Factor[Together[2 logD[p] + logDb + 2 s/y - logD[q]]],
   Factor[Together[(1 + y) (1 - bb y/((1 + y) cc)) - nratio]],
   Factor[Together[((s + 1) D[vfun, y] + 2 vfun logD[q])/cc - nratio]],
   Factor[Together[1 - bb/(cc + 2 p)]],
   And @@ Flatten[Table[FullSimplify[Map[(# == 0) &, lieMetric[kv[sg]], {2}],
    Assumptions -> y > 0], {sg, {-1, 1}}]],
   And @@ Flatten[Table[FullSimplify[Thread[
    derv[kv[sg], ell] - derv[ell, kv[sg]] + bd[sg] ell == {0, 0, 0}],
    Assumptions -> y > 0], {sg, {-1, 1}}]],
   Factor[Together[lift[1, w]]],
   Factor[Together[lift[-1, p] - (cc - 2 p y)]]
  };
  checks
]
