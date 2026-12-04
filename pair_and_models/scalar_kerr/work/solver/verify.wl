(* M=1, scalar, Fourier exp(-I w t + I m phi); algebraic identities on 0<x,y<1. *)
Clear["Global`*"];
p = 1-x; rp = 1+gap/2;
l = I w gap/p^2 + (2 I w-1)/p - I sig/x;
k = sig p^2 + 2 w rp x p + w gap x^2;
b = p^2(1-2 I sig)+2 x(I w gap+(2 I w-1)p);
c = I w gap+2 I w-1+4 w gap sig-(4 I w-1)(x+2 I sig p);
check[z_] := Factor[Together[z]];
radialCheck = check /@ {p^2(1+2 x l)-b,p^2(D[x l,x]+x l^2)+k^2/(x p^2)-c};
f = kap+(1-kap)y;
yy = y/f;
dx = f^2/kap;
q = 1-y;
au = y f q^2;
bu = 2 (1-kap)y q^2 + b0 kap q^2 + 2 y (I w gap f/kap+(2 I w-1)q);
ax = yy(1-yy)^2;
bx = b0(1-yy)^2+2 yy(I w gap+(2 I w-1)(1-yy));
cx = c0+c1 yy;
vx = f v[y];
original = ax dx D[dx D[vx,y],y]+bx dx D[vx,y]+cx vx;
mapped = au f v''[y]+(bu f+2 au(1-kap))v'[y]+((1-kap)bu+c0 f+c1 y)v[y];
mapCheck = check /@ (Coefficient[Expand[original-mapped],#]& /@ {v[y],v'[y],v''[y]});
{radialCheck,mapCheck}

