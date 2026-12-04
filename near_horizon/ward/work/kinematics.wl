(* Separated leading Hertz primary; local chart -1<u<1 (theta used here).
   The K variation of the radial profile uses R'/R and never changes
   the branch of a complex power. Independently expand the MST diagonal
   and the area of an ingoing Kerr sphere near Delta=0. *)
Module[{t,x,th,ph,m,d,v,sn,weight,coords,kp,ell,mm,eb,one,act,cov,q,
    ampLog,checks,clearQ,e,u,a,ap,sp,n,nu,h,j,bb,bb0,betaprime,
    om,c,sep,diag,f,epsCoeff,ar,a2,deltaK,meas,slope},
  coords={t,x,th,ph};kp=Exp[t]{1,-x-1,0,2};
  q=Exp[t](x+1)/(x-1);
  act[u_]:=kp.Table[D[u,k],{k,coords}];
  cov[v_]:=Table[act[v[[i]]]+Sum[v[[l]]D[kp[[l]],coords[[i]]],{l,4}],{i,4}];
  ell=(1+Cos[th]^2){1,-2/(x^2-1),0,0};
  one={x-1,0,0,1};mm=Sin[th] one+{0,0,Exp[I th],0};
  eb={2/(x^2-1),1,0,-2/(x+1)};
  weight=1/2+I(m-d);a=5/2-I(m+d);
  ampLog=Exp[t](-weight+2I m-(x+1)(4x/(x^2-1)-a/(x+1)));
  clearQ[v_]:=AllTrue[Flatten[{v}],TrueQ[Factor[#]===0]&];
  v=-1/2-I d;j=v(v+1);h=n+1/2-I d;
  sn=-I h;om=m Sqrt[1-e^2]+e sn;c=Sqrt[1-e^2]om/2;
  sep=bb0+ap (c-m/2)+c^2-2m c;
  diag=nu(nu+1)-sep-sp(sp+1)+om^2+om e sn(1+(sp^2+om^2)/(nu(nu+1)));
  f=(7m-ap)/2+m(sp^2+m^2)/j;
  epsCoeff=Factor[(D[diag,e]/.{e->0,nu->v})-sn f];
  (* Area density on a constant v,r cut, using u=cos(theta),
     ar=r^2+a^2, a2=a^2. Away from a horizon a Delta term survives. *)
  meas=Sqrt[ar^2-a2 deltaK(1-u^2)];
  slope=Assuming[ar>0&&a2>0,FullSimplify[
      2Pi Integrate[D[meas,deltaK]/.deltaK->0,{u,-1,1}]]];
  checks=<|"LKell=q ell"->clearQ[cov[ell]-q ell],
     "LKm=0"->clearQ[cov[mm]],"ell(q)=0"->clearQ[eb.Table[D[q,k],{k,coords}]],
     "LKpsi/psi=-2q"->clearQ[ampLog+2q],
     "MST first-order diagonal"->epsCoeff,"area d/dDelta"->slope|>;
  Put[checks,FileNameJoin[{DirectoryName[$InputFileName],"kinematics.out"}]];
  checks]
