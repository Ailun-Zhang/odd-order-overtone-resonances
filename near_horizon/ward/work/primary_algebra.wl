(* Exact Lie action on the throat tetrad and primary radial Hertz amplitude.
   lambda below is the infinitesimal Kinnersley boost. *)
Module[{t,x,th,az,m,del,w,z,d,coords,k,l,mb,br,der,boost,sa,alpha,radlog,
        lam,chi,r,a,mass,areaSlope,areaAtHorizon,sphere,uu},
  z=x+1;d=x^2-1;w=1+Cos[th]^2;
  coords={t,x,th,az};
  der[v_,f_]:=Sum[v[[j]] D[f,coords[[j]]],{j,4}];
  br[v_,v2_]:=Table[Factor[der[v,v2[[j]]]-der[v2,v[[j]]]],{j,4}];
  k=Exp[t]{1,-z,0,2};l={2/d,1,0,-2/z};
  mb={0,0,1,I*w/(2 Sin[th])}/(Sqrt[2]*(1+I*Cos[th]));
  boost=Exp[t]*z/(x-1);sa=1/2+I*(m-del);alpha=5/2-I*(m+del);
  radlog=2/(x-1)+(2-alpha)/z;
  sphere=Sqrt[(r^2+a^2)^2-a^2*(r^2-2 mass r+a^2)*(1-uu^2)];
  (* Take r derivative at fixed parameters before imposing the horizon relation. *)
  areaAtHorizon=FullSimplify[D[sphere,r]/.mass->(r^2+a^2)/(2r),
       r>0 && Element[{a,uu},Reals]];
  areaSlope=Integrate[2 Pi areaAtHorizon,{uu,-1,1},Assumptions->r>0&&Element[a,Reals]];
  <|"Kell-boost*ell"->Factor[br[k,l]-boost*l],"Km"->br[k,mb],
    "Dlboost"->Factor[der[l,boost]],"Dmboost"->der[mb,boost],
    "KlogPsi+2boost"->Factor[Exp[t]*(-sa+2I*m-z*radlog)+2boost],
    "areaSlopeDifference"->Factor[areaSlope-8 Pi r+(4 Pi/3)*a^2*(r^2-a^2)/(r*(r^2+a^2))]|>
]

