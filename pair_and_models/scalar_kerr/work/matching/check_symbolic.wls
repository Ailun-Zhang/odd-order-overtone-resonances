(* Analytic check at positive radial u,x, with principal powers. *)
Clear["Global`*"];
lambda = m^2+h(h-1);
a0=h-I m; b0=1-h-I m; c=1-I nu;
op[f_]:=(1-u)^2 D[u D[f,u],u]+((m u+nu(1-u)/2)^2/u-lambda)f;
gauged[f_]:=(1-u)^2(u D[f,{u,2}]+(1-I nu)D[f,u])+(m^2 u+m nu(1-u)-lambda)f;
hypRule=P''[u]->((c-a0)b0 P[u]-(c-(c-a0+b0+1)u)P'[u])/(u(1-u));
ground=(1-u)^(1-h)P[u];
w=-I m x;
farRule=wh''[w]->(1/4-I m/w-(1/4-(h-1/2)^2)/w^2)wh[w];
far=wh[w]/x;
gauge=FullSimplify[u^(I nu/2)op[u^(-I nu/2)P[u]]-gauged[P[u]],Assumptions->0<u<1];
gauss=FullSimplify[gauged[ground]/.hypRule,Assumptions->0<u<1];
whit=Together[(D[x^2 D[far,x],x]+(m^2(1+x/2)^2-lambda)far)/.farRule];
weight=Simplify[h(h-1)-((7m^2/4-1/4-del^2)-7m^2/4)/.h->1/2+I del];
cancel=Together[1-b0/(a0-1+2-2h)];
pweight=1-h;
primary=FullSimplify[(gauged[(1-u)^(pweight+1)]/.nu->m-I(pweight+1))-2pweight(1-u)^(pweight+1),Assumptions->0<u<1];
{gauge,gauss,whit,weight,cancel,primary}

