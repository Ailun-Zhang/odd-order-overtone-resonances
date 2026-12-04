(* Run via WolframLanguageEvaluator or WolframScript. Units M=1. *)
Module[{r,v,y,u,b,d,f,a,gam,h,kr,op,atPeak,hp,k0,k1,
    pot,osc,solution,pol,src,p0,p1,p3,q0,q3,moment,avg,conj,
    hgrad0,hgrad3,hquad3,norm0,norm1,norm3,s,
    weight,derivSource,coeffs,g,j,cc,alpha,hpeak,prim,tcheck},
  f=1-2/r; pot=f/r^2; h=r+4Log[r]-2Log[r-2]; kr=f/r;
  op[expr_]:=Together[f D[expr,r]];
  atPeak[expr_,k_]:=FullSimplify[Nest[op,expr,k]/.r->3];
  a=Sqrt[-atPeak[pot,2]/2]; gam=1/Sqrt[27];
  b=atPeak[pot,3]/(6 a^(5/2)); d=atPeak[pot,4]/(24 a^3);
  hp=atPeak[h,1]; k0=atPeak[kr,0]; k1=atPeak[kr,1]/Sqrt[a];
  hpeak=h/.r->3;
  hgrad0=-gam hp/Sqrt[a]; hgrad3=2 gam hp/Sqrt[a];
  hquad3=(atPeak[pot,2]/atPeak[pot,0]+2gam atPeak[h,2]+(2gam hp)^2)/(2a);
  osc[p_,n_]:=Expand[D[p,{y,2}]+2I y D[p,y]-2I n p];
  pol[0]=1; pol[1]=y; pol[3]=y^3-3I y/2;
  (* Set the undetermined homogeneous coefficient to zero. *)
  solution[n_,rhs_,degree_,level_]:=Module[{trial,vars,eq},
    trial=Sum[If[k==n,0,u[k] y^k],{k,0,degree}];
    vars=Union[Cases[trial,_u,Infinity],If[level,{cc},{}]];
    eq=Thread[CoefficientList[osc[trial,n]-rhs-If[level,cc pol[n],0],y]==0];
    Expand[trial/.First[Solve[eq,vars]]]
  ];
  p0=solution[0,b y^3 pol[0],3,False];
  p1=solution[1,b y^3 pol[1],4,False];
  p3=solution[3,b y^3 pol[3],6,False];
  q0=solution[0,b y^3 p0+d y^4 pol[0],6,True];
  q3=solution[3,b y^3 p3+d y^4 pol[3],9,True];
  (* Conjugate the real-axis parent first, then continue the product. *)
  conj[p_]:=ComplexExpand[Conjugate[p]];
  moment[0]=1;
  moment[n_Integer?EvenQ]:=Factorial2[n-1](I/2)^(n/2);
  moment[_Integer]=0;
  avg[p_]:=Total[MapIndexed[#1 moment[First[#2]-1]&,CoefficientList[Expand[p],y]]];
  {norm0,norm1,norm3}=avg[pol[#]^2]&/@{0,1,3};
  src=Normal[Series[(1+s p0+s^2 q0)^2 conj[1+s p0+s^2 q0],{s,0,2}]]//Expand;
  weight=1+s g y+s^2 j y^2;
  derivSource=Sqrt[a] (D[src,y]+I y src)-3s(k0+s k1 y)src;
  coeffs=<|
    "U, a, b, d, H'_c, f_c/r_c"->{atPeak[pot,0],a,b,d,hp,k0},
    "cubic corrections p0 p1"->{p0,p1},
    "projected norm factors"->{norm0,norm1,norm3},
    "scalar n1 over epsilon (g free)"->Simplify[avg[Coefficient[(pol[1]+s p1)weight src,s,1]]/norm1],
    "derivative n1 leading divided by sqrt(L)"->(avg[Coefficient[pol[1]weight derivSource,s,0]]/norm1),
    "derivative n0 first (r7 slice)"->FullSimplify[avg[Coefficient[(1+s p0)weight derivSource,s,1]]/norm0/.g->hgrad0],
    "derivative n3 lower orders"->Table[FullSimplify[avg[Coefficient[(pol[3]+s p3+s^2 q3)weight derivSource,s,k]]/norm3],{k,0,1}],
    "derivative n3 first divided by epsilon (BL freezing)"->FullSimplify[avg[Coefficient[(pol[3]+s p3+s^2 q3)weight derivSource,s,2]]/norm3/.{g->0,j->-1}],
    "derivative n3 first divided by epsilon (general gradients)"->FullSimplify[avg[Coefficient[(pol[3]+s p3+s^2 q3)weight derivSource,s,2]]/norm3],
    "derivative n3 first divided by epsilon (r7 slice)"->FullSimplify[avg[Coefficient[(pol[3]+s p3+s^2 q3)weight derivSource,s,2]]/norm3/.{g->hgrad3,j->hquad3}]|>;
  prim=6v/(v^2-1)+2Log[(2+v)(1+v)/((2-v)(v-1))]+3Sqrt[3]Log[(Sqrt[3]-v)/(Sqrt[3]+v)];
  tcheck=FullSimplify[D[prim,v]+72/((v^2-1)^2(4-v^2)(3-v^2)),1<v<Sqrt[3]];
  alpha=1-1/Sqrt[3]-Log[54]-2Log[2]/(3Sqrt[3])+(1+2/Sqrt[3])Log[2+Sqrt[3]];
  Join[coeffs,<|"transport antiderivative residual"->tcheck,
    "T limit, frozen n=0 factor, R1/R0"->N[{alpha,Exp[alpha-gam hpeak],(2/27) Exp[gam hpeak-alpha]},16]|>]
]
