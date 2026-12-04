(* Independent check of the MP identity, the Bondi extraction, and
   the normalized tensor inner products for the 22 real parent pair. *)
Begin["SchwarzschildBondiCheck`"];
ClearAll["SchwarzschildBondiCheck`*"];
f=1-2 mass/r;
mu=lam-2; cap=mu+6 mass/r;
p=jj-r^2 ggD/2;
ktilde=kk+lam gg/2-2 p/r;
along=hh-2 pD+2 mass p/r^2;
dktilde=kkD+lam ggD/2-2 pD/r+2 f p/r^2;
psi=2r/lam (ktilde+2/cap (along-r dktilde));
reduced=r gg+2r/lam (kk+2/cap (hh-r kkD)-2lam jj/(r cap));
id=Together[psi-reduced];
(* Outgoing Bondi chart. j_parallel=-j_u+f j_r by definition. *)
bond=Limit[reduced/.{gg->ce/r,kk->ct2/(4r^2),hh->2massAspect/r,
                   kkD->-kap ct2/(4r^2),jj->mu ce/4},r->Infinity];
massAspect=(lam mu ce - nn2/kap)/8;
extraction=Together[bond-ce-(kap ct2-nn2/kap)/(lam mu)];
norm=Sqrt[15/(32Pi)]; yy=norm*(1-u^2); ss=1-u^2;
Tuu=D[yy,{u,2}]-u/ss D[yy,u]+3yy/ss;
Tup=2I(D[yy,u]+u yy/ss);
Tpp=-4yy-u ss D[yy,u]+3ss yy;
tnorm=FullSimplify[2Pi Integrate[ss^2 Tuu^2+2 Tup Conjugate[Tup]+Tpp^2/ss^2,{u,-1,1},
                               Assumptions->Element[u,Reals]],Assumptions->Element[u,Reals]];
With[{answer={id,extraction,tnorm}},End[];answer]

