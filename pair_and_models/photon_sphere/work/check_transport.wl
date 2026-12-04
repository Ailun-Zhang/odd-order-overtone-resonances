(* Equatorial, prograde orbit outside the horizon; M=1. *)
Module[{r, b, aa, w, pp, del, u, q, p, gamma, quad, hprime, h, k,
        gp, g, tau, d3, rho, wkb},
  aa = Sqrt[b] (3-b)/2;
  w = 2/(Sqrt[b](b+3));
  pp = r^2 + aa^2;
  del = r^2-2r+aa^2;
  u = (pp w-aa)^2/del-(1-aa w)^2;
  q = pp (pp w-aa)/del+aa(1-aa w);
  p = w(r-b) Sqrt[r(r+2b)];
  gamma = Sqrt[3](b-1)/(b(b+3));
  wkb = Assuming[1<b<=3 && r>b, FullSimplify[{
    del u-p^2,
    (2/b - (D[p,{r,2}]/D[p,r] /. r->b)),
    q/.r->b, (D[p,r]/q)/.r->b, 1-aa^2 w^2}]];
  (* Positive real lengths, r>3, principal logarithms.
     tau is the constant term in the expansion of d(log eta)/dr. *)
  h = r+4Log[r]-2Log[r-2];
  g = Exp[2 gamma h]/q /. b->3;
  tau = (D[q,r]/q - D[p,{r,2}]/(2 D[p,r]) /. {b->3}) /. r->3;
  d3 = FullSimplify[((D[g,{r,2}]/2-tau D[g,r])/g)/.r->3];
  (* An independent integration on the finite interval u=(r-R)/(1+r-R). *)
  quad[spin_] := Module[{R=2(1+Cos[2ArcCos[-spin]/3]),Pp,Pm,
                         int,v,rr,integrand,coefs},
    Pp=1+Sqrt[1-spin^2]; Pm=1-Sqrt[1-spin^2];
    hprime=1+2/(r-Pm)-2 Pp/((r-Pp)(r-Pm));
    rr=R+v/(1-v);
    integrand=(((gamma(q/p-hprime) /. b->R)
                -1/((r-R)(1+r-R)))/.r->rr)/(1-v)^2;
    int=NIntegrate[Evaluate[integrand],{v,10^-15,1-10^-15},
                   WorkingPrecision->55,AccuracyGoal->19,PrecisionGoal->19];
    k=((1-aa^2 w^2)^(1/4)/(2 Sqrt[2] Pi^(3/2) Sqrt[3] (q/.r->b))) /. b->R;
    N[{Exp[-int],k,k 3R Exp[-int]/2,2 Exp[int]/(3R)},14]
  ];
  <|"geometry"->wkb, "Schwarzschild derivative cubic Taylor coefficient"->d3,
    "rho, K1, K0, ratio at both spins"->(quad/@{0,7/10})|>
]
