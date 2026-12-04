(* Single-kernel exact audit, coordinates (t,x,u=cos(theta),phi).
   Rational angular chart on -1<u<1. Coordinate singularities are excluded.
   Use Get[".../work/geometry.wl"]. All symbols are defined in this file. *)
Module[{t,x,u,az,e,eta,a,surf,rad,stretch,r,horizon,sigma,p,q,dx,du,w,
  tensor,dyad,simp,metric,g0,g1,gam,b,clock,coords,zero,gi,conn,dconn,
  ric,lin,kp,km,lie,cas,zeta,gauge,alg,down,up,cm,gauge2,tests,scalar,
  plusGauge,deltaConn,hat,omegaX,radialIntegral,omegaB,omegaJ},
  tensor[v_,j_]:=Outer[Times,v,j];
  dyad[v_,j_]:=tensor[v,j]+tensor[j,v];
  simp[ar_]:=Map[Factor,ar,{-1}];
  zero[z_]:=AllTrue[Flatten[z],TrueQ[Factor[#]===0]&];
  coords={t,x,u,az}; dx={0,1,0,0}; du={0,0,1,0};
  w=1+u^2; surf=1-u^2; stretch=1+e eta;
  a=Sqrt[1-e^2]; r=1+e stretch x; horizon=1+e; sigma=r^2+a^2 u^2;
  p={(2(1+e)-a^2 surf+a surf e^2 eta)/stretch,0,0,-e a surf};
  q={(a(stretch x-1)(r+horizon)-e eta (r^2+a^2))/stretch,0,0,r^2+a^2};
  (* Square-completed advanced Kerr line element, regular before differentiating. *)
  metric=-(stretch^2 x^2-1)/sigma tensor[p,p]+stretch dyad[p,dx]+
      surf/sigma tensor[q,q]+sigma/surf tensor[du,du];
  g0=simp[metric/.e->0]; gam=simp[D[metric,e]/.e->0]; g1=gam/.eta->0;
  b=w tensor[{1,0,0,0},{1,0,0,0}]; clock=Exp[-t] b;
  gi=simp[Inverse[g0]];
  conn=Table[Factor[Sum[gi[[i,j]] (D[g0[[j,l]],coords[[k]]]+
          D[g0[[j,k]],coords[[l]]]-D[g0[[k,l]],coords[[j]]])/2,{j,4}]],
          {i,4},{k,4},{l,4}];
  dconn=Table[Factor[Sum[gi[[i,j]] ((D[gam[[j,l]],coords[[k]]]+
          D[gam[[j,k]],coords[[l]]]-D[gam[[k,l]],coords[[j]]])/2-
          Sum[gam[[j,n]] conn[[n,k,l]],{n,4}]),{j,4}]],{i,4},{k,4},{l,4}];
  ric[ga_]:=Table[Sum[D[ga[[j,k,l]],coords[[j]]]-D[ga[[j,k,j]],coords[[l]]]+
     Sum[ga[[j,j,i]] ga[[i,k,l]]-ga[[j,l,i]] ga[[i,j,k]],{i,4}],{j,4}],{k,4},{l,4}];
  (* Linear curvature via polarization of the connection polynomial. *)
  lin=(ric[conn+dconn]-ric[conn-dconn])/2;
  kp=Exp[t]{1,-(x+1),0,2}; km=Exp[-t]{1,x-1,0,0};
  lie[v_,h_]:=Table[Factor[Sum[v[[j]] D[h[[k,l]],coords[[j]]]+
      D[v[[j]],coords[[k]]] h[[j,l]]+D[v[[j]],coords[[l]]] h[[k,j]],{j,4}]],
      {k,4},{l,4}];
  cas[h_]:=D[h,{t,2}]-(lie[kp,lie[km,h]]+lie[km,lie[kp,h]])/2;
  zeta={0,-2(x-1),0,0};
  gauge[f_]:={f,-x D[f,t]-D[f,{t,2}],0,f+D[f,t]};
  gauge2=gauge[Exp[-2t]/12]; (* L_gauge2 g0 = exp(-2t) B *)
  plusGauge=Exp[2t]{eta-2,4-4 eta-2 (eta-2)x,0,3 eta-6};
  (* Densitized Einstein-Hilbert symplectic current, without 1/(16 pi).
     Christoffel second variations cancel between the antisymmetrized terms. *)
  deltaConn[h_]:=Table[Factor[Sum[gi[[i,j]] ((D[h[[j,l]],coords[[k]]]+
        D[h[[j,k]],coords[[l]]]-D[h[[k,l]],coords[[j]]])/2-
        Sum[h[[j,n]] conn[[n,k,l]],{n,4}]),{j,4}]],{i,4},{k,4},{l,4}];
  hat[h_]:=simp[gi.h.gi-Tr[gi.h] gi/2];
  omegaX[q_]:=Module[{dq=deltaConn[q],hp=hat[gam],hq=hat[q]},
   Factor[2w Sum[-hp[[j,l]]dq[[2,j,l]]+hp[[2,j]]dq[[l,j,l]]
            +hq[[j,l]]dconn[[2,j,l]]-hq[[2,j]]dconn[[l,j,l]],{j,4},{l,4}]]];
  radialIntegral[f_]:=FullSimplify[2 Pi Integrate[f,{u,-1,1},
      Assumptions->(x>1&&Element[eta,Reals]),GenerateConditions->False],
      x>1&&Element[eta,Reals]];
  omegaB=radialIntegral[omegaX[b]];omegaJ=radialIntegral[omegaX[g0]];
  (* In F_1 tensor M_1, the two weight-one vectors are f0 v0, f(-1) v1.
     down/up below restrict K_+ and K_- between weights one and zero. *)
  down={{-2,2}}; up={{1},{1}}; cm=-up.down;
  tests=<|"pullback"->zero[gam-g1+2 eta b],"Ric0"->zero[ric[conn]],
   "linearRic"->zero[lin],"Killing"->(zero[lie[#,g0]]& /@ {kp,km}),
   "Cgamma"->zero[cas[gam]-2 gam-lie[zeta,g0]],
   "CB"->zero[cas[b]-2b],"Kminus2g1"->zero[lie[km,lie[km,g1]]],
   "Kminus2primed+12etaBexp"->zero[lie[km,lie[km,gam]]+12 eta Exp[-2t] b],
   "Kplus2primedGauge"->zero[lie[kp,lie[kp,gam]]-
      lie[Exp[2t]{eta-2,-2(eta-2)x+4(1-eta),0,3(eta-2)},g0]],
   "Kplus2primedGauge"->zero[lie[kp,lie[kp,gam]]-lie[plusGauge,g0]],
   "gaugeExp-2"->zero[lie[gauge2,g0]-Exp[-2t]b],
   "clockGauge"->zero[lie[gauge[-t Exp[-t]/4],g0]-clock],
   "raisedClock"->zero[lie[kp,clock]-b],"BStationaryGauge"->zero[lie[gauge[t/2],g0]-b],
   "omegaX(gamma,B)"->omegaB,"omegaX(gamma,g0)"->omegaJ,
   "nonsecularPureGauge"->zero[lie[gauge[Exp[-t]],g0]],
   "Cweight1"->cm,"rankKplus"->MatrixRank[down],"rankC"->MatrixRank[cm],
   "Csquared"->cm.cm|>;
  tests
]

