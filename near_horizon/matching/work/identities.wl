(* Real exterior r>1+e, 0<e<1, |mu|<1. No parallel kernels. *)
Module[{rp,rm,a2,del,b,big,d,height,assume,gtt,h,v,vr,li,lap,checks,
        r,e,mu,x,k,s,z,l,cf,pot,left,test,field,t,n,y,ell,te,th},
rp = 1+e; rm = 1-e; a2 = 1-e^2; del = (r-rp)(r-rm);
b = 2 rp; big = r^2+a2; d = big-2 b;
height = r+2 Log[r-rm] - (rp/e) Log[(r-rp)/(r-rm)];
assume = 0<e<1 && r>1+e && -1<mu<1 && x>1 && Element[{s,k},Reals];
gtt = (d^2-big^2)/del+a2(1-mu^2);
h = 1/r;
v = D[del D[h,r],r]+k (D[d,r] h+2 d D[h,r])+k^2 gtt h;
vr = -2 (r-a2)/r^3+2 k (2 b-a2)/r^2+
    k^2/r (-4 b (r+rp)/(r-rm)+a2(1-mu^2));
li[t_] := D[cf[r] D[t,r],r]+pot[r] t;
(* Axisymmetric electric shear potential on the unit sphere. *)
lap[t_] := D[(1-mu^2) D[t,mu],mu];
te[t_] := z^2 D[t,{z,2}]-2z D[t,z]-(ell-1)(ell+2)t;
th[t_] := y(1+y)D[t,{y,2}]+(2+6y)D[t,y]+(6-ell(ell+1))t;
checks = {
  del D[height,r]-d, v-vr,
  ((Cancel[(vr /. {r->1+e x,k->e s})/e] /. e->0) -(-2x+6s-16s^2/(x+1))),
  (vr /. {e->0,k->0,r->1+z})+2z/(1+z)^3,
  left[r] li[test[r]]-test[r] li[left[r]]-
    D[cf[r] (left[r] test'[r]-left'[r] test[r]),r],
  D[del D[h,r] field[r]^2,r] - D[del D[h,r],r] field[r]^2-
    2 del D[h,r] field[r] field'[r],
  Table[lap[lap[LegendreP[l,mu]]+2 LegendreP[l,mu]]-
    (l-1) l (l+1) (l+2) LegendreP[l,mu],{l,0,8}],
  te[z^(ell+2)],te[z^(1-ell)],
  Table[With[{poly=Sum[Pochhammer[2-ell,n] Pochhammer[ell+3,n] (-y)^n/
                        (Pochhammer[2,n] n!),{n,0,ell-2}]},
      {th[poly],Coefficient[poly,y,ell-2]-Pochhammer[ell+3,ell-2]/Pochhammer[2,ell-2]}],
      {ell,2,8}]
};
FullSimplify[checks,Assumptions->assume && z>0]
]
