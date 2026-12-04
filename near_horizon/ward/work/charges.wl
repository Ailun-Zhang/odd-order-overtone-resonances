(* Off-shell Einstein-Hilbert symplectic current density. All integrations
   use u=cos(theta), dphi du >0, signature -+++, and omit 1/(16 Pi).
   Standalone rational calculation of the clock and scale/slope pairings. *)
Module[{x,u,t,phi,eta,coord,w,s2,d,z,dt,dx,du,dphi,pp,qq,dp,dq,g,gi,
   b,c,ng,q,zz,kp,km,outer,sym,lie,conn,dconn,den,dpinv,first,omega,
   radial,sph,grad2,lap,source,yvec,dens,base,clock,angular,slope,gauge,
   primitive,fluxclock},
  coord={t,x,u,phi}; w=1+u^2;s2=1-u^2;d=x^2-1;z=x-1;
  {dt,dx,du,dphi}=IdentityMatrix[4];outer[a_,j_]:=Outer[Times,a,j];
  sym[a_,j_]:=outer[a,j]+outer[j,a];
  pp=w dt;qq=2(z dt+dphi);dp=2 dt-s2 dphi;dq=d dt+2x dphi;
  g=Map[Factor,-d/w outer[pp,pp]+sym[pp,dx]+s2/w outer[qq,qq]+w/s2 outer[du,du],{2}];
  b=w outer[dt,dt];c=Exp[-t] b;ng=-Exp[-t] g;
  q=Map[Factor,d/w*(2x/w outer[pp,pp]-sym[dp,pp])+sym[dp,dx]+
          s2/w*(sym[dq,qq]-2x/w outer[qq,qq])+2x/s2 outer[du,du]-2 eta b,{2}];
  gi=Map[Factor,Inverse[g],{2}];den=2w;
  conn=Table[Factor[Sum[gi[[i,j]] (D[g[[j,l]],coord[[k]]]+D[g[[j,k]],coord[[l]]]-
          D[g[[k,l]],coord[[j]]])/2,{j,4}]],{i,4},{k,4},{l,4}];
  dconn[h_]:=Table[Factor[Sum[gi[[i,j]]*((D[h[[j,l]],coord[[k]]]+D[h[[j,k]],coord[[l]]]-
          D[h[[k,l]],coord[[j]]])/2-Sum[h[[j,n]]conn[[n,k,l]],{n,4}]),{j,4}]],{i,4},{k,4},{l,4}];
  dpinv[h_]:=Map[Factor,den*(Tr[gi.h]*gi/2-gi.h.gi),{2}];
  first[m_,v_]:=Sum[m[[a,j]] v[[2,a,j]]-m[[2,j]] v[[a,j,a]],{a,4},{j,4}];
  omega[a_,j_]:=Factor[first[dpinv[a],dconn[j]]-first[dpinv[j],dconn[a]]];
  kp=Exp[t]{1,-(x+1),0,2};km=Exp[-t]{1,x-1,0,0};
  lie[v_,h_]:=Table[Factor[Sum[v[[j]] D[h[[a,k]],coord[[j]]]+
          D[v[[j]],coord[[a]]] h[[j,k]]+D[v[[j]],coord[[k]]] h[[a,j]],{j,4}]],{a,4},{k,4}];
  sph[expr_]:=FullSimplify[2 Pi Integrate[expr/.t->0,{u,-1,1},
        Assumptions->x>1&&Element[eta,Reals]],x>1&&Element[eta,Reals]];
  clock=sph[omega[q,lie[kp,c]]]/2;
  base=sph[omega[q,lie[kp,ng]]]/2;
  slope=sph[omega[q,lie[kp,lie[km,q]]]]/2;
  (* DG(f g) = g Box f - Hess f in four Ricci-flat dimensions. *)
  grad2=Table[D[-Exp[-t],coord[[a]],coord[[j]]]-
          Sum[conn[[k,a,j]] D[-Exp[-t],coord[[k]]],{k,4}],{a,4},{j,4}];
  source=Map[Factor,g Tr[gi.grad2]-grad2,{2}];
  angular=sph[Factor[den gi[[2]].source.dphi]];
  <|"unitClock"->clock,"scaleDefect"->base,"slopeDefect"->slope,
    "NJaxial"->angular,"clockDensityHalf"->Factor[omega[q,b]/2],
    "scaleDensityHalf"->Factor[omega[q,g]/2]|>
]

