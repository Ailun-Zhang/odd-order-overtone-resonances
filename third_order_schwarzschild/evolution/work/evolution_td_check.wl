(* Evaluate in the Wolfram Language. x=2/r, t denotes hyperboloidal time. *)
Clear[x,t,h,p,boost,v,star,u,lam,rb,vsch,ll];
p=x^2(1-x);
h=2/x-2 Log[x]-2 Log[1-x];
boost=1-2 x^2;
star[a_]:=-p D[a,x]/2-boost D[a,t];
lam=(ll-1)(ll+2)/2;
rb=2/x;
vsch=(1-2/rb)(2 lam^2(lam+1)rb^3+6lam^2 rb^2+18lam rb+18)/
  (rb^3(lam rb+3)^2);
v=(2lam^2(lam+1)+3lam^2 x+9lam x^2/2+9x^3/4)/(lam+3x/2)^2;
target=p D[u[x,t],{x,2}]+D[p,x] D[u[x,t],x]+4boost D[u[x,t],x,t]-
  8x D[u[x,t],t]-16(1+x)D[u[x,t],{t,2}]-v u[x,t];
FullSimplify[{-p D[h,x]/2-boost,4 vsch/p-v,
  4(star[star[u[x,t]]]-D[u[x,t],{t,2}]-vsch u[x,t])/p-target},
  Assumptions->0<x<1 && Element[ll,Integers] && ll>=2]
