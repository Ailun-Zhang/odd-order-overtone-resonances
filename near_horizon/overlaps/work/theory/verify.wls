(* Exact checks on the real finite-temperature patch, Xi>1, 0<u<1.
   phi is the symmetric fiber angle, phi_corotating = phi + tau. *)
Module[{tau,x,phi,coords,ff,root,hh,ee,ll,br,red,g,lie,kills,brackets,
    gradlog,primaryWard,act,cas,ans,casSep,nu0,c1,b,ang,gauged,
    ground,excited,groundCheck,descCheck,sourceCheck,betaCheck,
    xm,staticCheck,p,m,u,n,w,nu,la,rr},
  coords={tau,x,phi}; ff=x^2-1; root=Sqrt[ff];
  hh={-1,0,0};
  ee=Exp[tau]{x/root,-root,-1/root};
  ll=Exp[-tau]{x/root,root,-1/root};
  br[a_,b_]:=Table[a.D[b[[j]],{coords}]-b.D[a[[j]],{coords}],{j,3}];
  red[z_]:=FullSimplify[z,Assumptions->x>1 && 0<u<1 && Element[{tau,m},Reals]];
  g={{-ff+la x^2,0,la x},{0,1/ff,0},{la x,0,la}};
  lie[a_]:=Table[a.D[g[[i,j]],{coords}]+
        Sum[g[[k,j]]D[a[[k]],coords[[i]]]+g[[i,k]]D[a[[k]],coords[[j]]],{k,3}],
        {i,3},{j,3}];
  kills=And@@(TrueQ[red[lie[#]]==ConstantArray[0,{3,3}]]&/@{hh,ee,ll});
  brackets=red[{br[hh,ee]+ee,br[hh,ll]-ll,br[ee,ll]-2hh}]==ConstantArray[0,{3,3}];
  gradlog={-w,(-w x-I m)/ff,I m};
  primaryWard=red[{hh.gradlog-w,ee.gradlog}];
  act[a_,z_]:=a.D[z,{coords}];
  cas[z_]:=act[hh,act[hh,z]-z]-act[ll,act[ee,z]];
  ans=Exp[-I(nu-m)tau+I m phi]rr[x];
  casSep=red[cas[ans]/Exp[-I(nu-m)tau+I m phi]-
         (D[ff rr'[x],x]+(((nu+m(x-1))^2/ff)-m^2)rr[x])];
  ang=m^2+p(p-1); nu0=m-I p; c1=-p-I m; b=p-I m;
  gauged[f_,v_]:=(1-u)^2(u D[f,{u,2}]+(1-I v)D[f,u])+
        (m^2 u+m v(1-u)-ang)f;
  ground=(1-u)^p; excited=ground(1-b u/c1);
  groundCheck=red[gauged[ground,nu0]/ground];
  descCheck=red[gauged[excited,nu0-I]/ground];
  sourceCheck=red[gauged[(1-u)^(p+1),nu0-I]/(1-u)^(p+1)-2p];
  betaCheck=Together[1-b/(c1+2p)];
  staticCheck=FullSimplify[(D[xm^2 D[xm^n Log[xm],xm],xm]-
        n(n+1)xm^n Log[xm])/xm^n-(2n+1),Assumptions->xm>0];
  <|"Killing"->kills,"brackets"->brackets,"highestWeight"->primaryWard,
    "separatedCasimir"->casSep,"ground"->groundCheck,"descendant"->descCheck,
    "cubic"->sourceCheck,"beta"->betaCheck,"staticLog"->staticCheck,
    "coincidentAuxiliaryPrimary"->With[{w=3/2-I(945958469179/10^12)},
        N[Beta[1-w-2I,2w-1],24]]|>
]
