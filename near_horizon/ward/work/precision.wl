(* High-precision difference of full Einstein tensors. The leading radiation
   gauge field tables are clock input, independent of the curvature algorithm.
   First Get this file, then auditPrecision[radius, quadratureOrder].
   The binary64 script independently constructs the Hertz field as well.
   Keep the spectral truncation fixed at 26 basis functions. *)
SetSystemOptions["ParallelOptions" -> {"MKLThreadNumber" -> 1,
  "ParallelThreadNumber" -> 1}];
auditRoot = DirectoryName[$InputFileName];
auditPrecision[radius_Integer, count_Integer] := Module[
 {prec=94,step=10^-16,upstream,amp,gdata,gpair,ell,uMat,angular,vals,vecs,idx,
  v,coeff,delta,eta,sval,rad,poly,var,spol,spolp,func,parFn,bgFn,gamFn,
  x0,th0,ss0,mm0,aa0,r0,r1,y0,y1,fill,extend,gbase,gamma,hA,hB,hM,
  metric,gi0,gHat,gUp,k,quadMat,nodes,weights,rows,ein,stencil,phase,
  sumdirections,oneDirection,parts,flux,term,loc,raw,s0,fields,all},
 upstream=FileNameJoin[{DirectoryName[DirectoryName[auditRoot]],"near_horizon/clock"}];
 amp=Get[FileNameJoin[{upstream,"amp_reduced.m"}]];
 gdata=Get[FileNameJoin[{upstream,"g0_derivs.m"}]];
 gpair=Get[FileNameJoin[{upstream,"g0g1.m"}]];
 ell=Range[2,28];
 uMat=DiagonalMatrix[4/(ell*(ell+1))]+
      With[{off=(Rest[ell]^2-4)/(Rest[ell] Sqrt[4 Rest[ell]^2-1])},
        DiagonalMatrix[off,1]+DiagonalMatrix[off,-1]];
 angular=(DiagonalMatrix[ell*(ell+1)-2]-4 uMat-uMat.uMat)[[;;26,;;26]];
 {vals,vecs}=Eigensystem[N[angular,prec]];
 idx=First[Ordering[vals,1]];v=Sign[vecs[[idx,1]]] vecs[[idx]];
 coeff=v Sqrt[(2 Range[0,25]+5)/32];
 delta=Sqrt[19/4-vals[[idx]]];
 eta=1-((14-v.((-4 uMat-2 uMat.uMat)[[;;26,;;26]]).v)/2+
            16/(-1/4-delta^2))/(2 delta);
 sval=1/2+I*(2-delta);
 poly=(1+var)^2 Sum[coeff[[j+1]] JacobiP[j,0,4,var],{j,0,25}];
 spol=Function[{y0},Evaluate[poly/.var->y0]];
 spolp=Function[{y0},Evaluate[D[poly,var]/.var->y0]];
 parFn=Function[{x0,th0,ss0,mm0,aa0,r0,r1,y0,y1},Evaluate[
   amp/.{x->x0,th->th0,s->ss0,m->mm0,Aa->aa0,rr[0]->r0,rr[1]->r1,sS[0]->y0,sS[1]->y1}]];
 bgFn=Function[{x0,th0},Evaluate[gdata/.{x->x0,th->th0}]];
 metric=gpair[[2]]-2 eta (1+Cos[th]^2) DiagonalMatrix[{1,0,0,0}];
 gamFn=Function[{x0,th0},Evaluate[
   {metric,D[metric,x],D[metric,th],D[metric,{x,2}],D[metric,x,th],D[metric,{th,2}]} /.{x->x0,th->th0}]];
 extend[{h_,hx_,hy_,hxx_,hxy_,hyy_},kk_,ll_]:={h,{kk h,hx,hy,ll h},
   {{kk^2 h,kk hx,kk hy,kk ll h},{kk hx,hxx,hxy,ll hx},
    {kk hy,hxy,hyy,ll hy},{kk ll h,ll hx,ll hy,ll^2 h}}};
 rad[z_]=(z^2-1)^2 ((z+1)/2)^(-5/2+I*(2+delta));
 {r0,r1}=N[{rad[var],D[rad[var],var]}/.var->radius,prec];
 k={1,-(radius+1),0,2};
 (* Einstein tensor of a single fully perturbed metric; no perturbation ring. *)
 ein[{g_,dg_,dd_}]:=Module[{gi,l,p,rr,sc,hq,q4},
   gi=Inverse[g];
   l=Table[(dg[[b,a,c]]+dg[[c,a,b]]-dg[[a,b,c]])/2,{a,4},{b,4},{c,4}];
   p=ArrayReshape[l,{4,16}];
   q4=ArrayReshape[Transpose[p].gi.p,{4,4,4,4}];
   rr=Table[Sum[gi[[a,c]]*((dd[[b,c,a,d]]+dd[[a,d,b,c]]-dd[[a,c,b,d]]-dd[[b,d,a,c]])/2+
           q4[[a,d,b,c]]-q4[[a,c,b,d]]),{a,4},{c,4}],{b,4},{d,4}];
   sc=Tr[gi.rr];rr-g*sc/2];
 quadMat=With[{off=Range[count-1]/Sqrt[4 Range[count-1]^2-1]},
     DiagonalMatrix[off,1]+DiagonalMatrix[off,-1]];
 {nodes,weights}=Eigensystem[N[quadMat,prec]];weights=2 weights[[All,1]]^2;
 rows=Table[Module[{y=nodes[[j]],thv,xx=N[radius,prec],u,sn,zero,egp,egm},
   thv=ArcCos[y];sn=Sin[thv];
   gbase=N[bgFn[xx,thv],prec];gamma=extend[gamFn[xx,thv],0,0];
   gi0=Inverse[gbase[[1]]];
   gUp[g_]:=gi0.g.gi0;gHat[g_]:=gUp[g]-Tr[gi0.g] gi0/2;
   flux[T_]:=gi0[[2]].T.k;term[g_,T_]:=gHat[g][[2]].T.k;
   loc[g_,T_]:=term[g,T]+k[[2]] Tr[gUp[g].T]/2;
   hA=extend[parFn[xx,thv,sval,2,vals[[idx]],r0,r1,spol[y],-sn spolp[y]],-sval,2 I];
   hB=Conjugate[extend[parFn[xx,thv,Conjugate[sval],-2,vals[[idx]],Conjugate[r0],
          Conjugate[r1],spol[-y],sn spolp[-y]],-Conjugate[sval],-2 I]];
   hM=hA+(477885752539053 I/10^15) hB;
   zero=ein[gbase];egp=ein[gbase+step gamma];egm=ein[gbase-step gamma];
   oneDirection[f_]:=Module[{pp,pm,mp,mm,sec,mixed,third},
     pp=ein[gbase+step*(gamma+f)];pm=ein[gbase+step*(gamma-f)];
     mp=ein[gbase-step*(gamma-f)];mm=ein[gbase-step*(gamma+f)];
     sec=(ein[gbase+step f]+ein[gbase-step f]-2 zero)/step^2;
     mixed=(pp-pm-mp+mm)/(4 step^2);
     third=(pp+pm-2 egp-mp-mm+2 egm)/(2 step^3);
     {flux[third],2 term[f[[1]],mixed],-loc[gamma[[1]],sec]}];
   parts=Table[oneDirection[Re[f]]+oneDirection[Im[f]],{f,{hA,hB,hM}}];
   4 Pi (1+y^2) weights[[j]] parts],{j,count}];
 all=Total[rows];
 Table[With[{s=all[[j]]},Join[{radius,count,{"A","Bbar","mix"}[[j]]},N[s,24],
     With[{dif=-s[[1]]+s[[2]]-s[[3]]},{N[dif,9],N[Abs[dif]/Max[Abs[s]],6]}]]],{j,3}]
]

