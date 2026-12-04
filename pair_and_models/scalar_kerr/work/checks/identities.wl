(* Kerr scalar checks. M=1, 0<d=2 epsilon<=2, 0<x<1, -1<mu<1.
   The matching identities are meromorphically continued from the convergent
   beta integral. The one-weight scalar h=1/2+i delta has real delta>0. *)
Module[{x, mu, d, w, sg, sep, p, rp, rm, r, a2, am, dr, lnf, b, c, a,
        hx, jx, p2, gtt, gtp, gpp, h, m, h1, h2, c1,
        u, op, field, grad, f1, f2, f3, y, lam, V,
        check, out},
  check[v_] := Factor[Together[v]];
  p=1-x; rp=1+d/2; rm=1-d/2; a2=1-d^2/4; am=2rp w-d sg;
  r=rm+d/p; dr=(r-rp)(r-rm); p2=x p^2;
  hx=d/p^2+2/p-(2rp/d)/x; jx=a/(d x);
  lnf=-1/p+I w(d/p^2+2/p)-I sg/x;
  b=p^2(1-2I sg)+2x(I w d+(2I w-1)p);
  c=I w d+2I w-1+4w d sg-(4I w-1)(x+2I sg p)+2am w-a2 w^2-sep;
  V=((r^2+a2)w-am)^2/dr-a2 w^2+2am w-sep;
  gtt=a2(1-mu^2)-(r^2+a2)^2/dr+p2 hx^2;
  gtp=-2a r/dr-p2 hx jx;
  gpp=1/(1-mu^2)-a^2/dr+p2 jx^2;
  field=u[x,y];
  op[v_]:=D[f1[x,y] D[v,x]+f2[x,y] D[v,y],x]+D[f2[x,y] D[v,x]+f3[x,y] D[v,y],y];
  grad=f1[x,y] D[field,x]^2+2f2[x,y] D[field,x]D[field,y]+f3[x,y]D[field,y]^2;
  h1=h-I m; h2=1-h-I m; c1=h1-1;
  (* At reflected weight zero, P0=1 and P1=1-h2 x/c1.
     B(c+1,beta)/B(c,beta) = c/(c+beta). *)
  out=<|
    "radial first derivative" -> check[p^2+2p2 lnf-b],
    "radial potential" -> check[p2(D[lnf,x]+lnf^2)+p^2 lnf+V-c],
    "regular inverse metric" -> (check /@ {
       gtt-(a2(1-mu^2)-8rp-16rp p/d),gtp+a(1+4p/d),gpp-1/(1-mu^2)}),
    "derivative product identity" -> Expand[op[field^3]/6-field grad-field^2 op[field]/2],
    "quartic spherical projection" -> 2Pi Integrate[(Sqrt[15/(32Pi)](1-mu^2))^4,{mu,-1,1}],
    "indicial roots residual" -> (check /@ ((#(# +1)+m^2-lam & /@ {h-1,-h}) /. lam -> m^2+h(h-1))),
    "one-branch cubic overlap / Beta" -> check[1-h2/(c1+2-2h)]|>;
  out
]
