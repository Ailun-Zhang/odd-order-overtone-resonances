(* Independent complete lift to the tangent bundle in coordinates tau,x,mu,phi.
   dv = dtau/k', d(ingoing phi) = dphi+Omega' dv. *)
$HistoryLength=0;
SetEnvironment[{"OPENBLAS_NUM_THREADS" -> "1","OMP_NUM_THREADS" -> "1","MKL_NUM_THREADS" -> "1"}];
Module[{d,e,eta,aa,kap,kp,op,r,x,mu,sn,sig,one,vt,vp,vx,vm,two,metric,g0,g1,
 lift,vars,ten,xa,v,radv,ph,vec,advSig,dv1,dv2,vv,vf,vr,adv,pull,base,
 physicalRates,rates,mapOK,formOK,zero10,diff10,thetaErr,rem,tx,scaled,
 timelike,radial,lead},
d=1+e eta; aa=Sqrt[1-e^2]; kap=e/(2(1+e)); kp=kap d;
op=aa/(2(1+e))-e eta kap; r=1+e d x; sn=1-mu^2;
sig=r^2+aa^2 mu^2;
(* e(dv-a sin^2 dphiIn) and ((r^2+a^2)dphiIn-a dv), rationalized. *)
one=(2(1+e)-aa^2 sn+aa sn e^2 eta)/d vt-e aa sn vp;
two=(aa (d x-1)(r+1+e)-e eta (r^2+aa^2))/d vt+(r^2+aa^2)vp;
metric=-(d^2 x^2-1)one^2/sig+2 d one vx+sig vm^2/sn+sn two^2/sig;
g0=metric/.e->0; g1=D[metric,e]/.e->0;
(* Exp[tau] L_X on stationary covariant line elements; generator lowered
   here by its Lie action, with the full Jacobian on tangent velocities. *)
lift[f_]:=(x-1)D[f,x]-vt D[f,vt]+(vx-(x-1)vt) D[f,vx];
vars={vt,vx,vm,vp};
ten[f_]:=Flatten[Table[Factor[D[f,vars[[i]],vars[[j]]]],{i,4},{j,i,4}]];
(* Direct finite-Kerr Lie derivative before pulling back, via two Jacobians.
   In advanced coordinates metric and generator are stationary after removing
   the decay factor. A constant (at fixed e) linear coordinate map is used. *)
xa={v,radv,mu,ph}; vec={1/kp,radv-1-e d,0,op/kp};
advSig=radv^2+aa^2 mu^2;
dv1=vv-aa sn vf;
dv2=(radv^2+aa^2)vf-aa vv;
adv=-((radv-1)^2-e^2)dv1^2/advSig+2 dv1 vr+advSig vm^2/sn+sn dv2^2/advSig;
pull={radv->r,vv->vt/kp,vr->e d vx,vf->vp+op vt/kp};
(* Apply chain rule to the three one-forms and Sigma at e=0,1 via the identity
   of their complete-lift vector coefficients, before expanding the rational metric. *)
base={0,vec[[2]]/(e d),0,0}/.radv->r;
physicalRates={-kp vv vec[[1]],vr-kp vv vec[[2]],0,-kp vv vec[[4]]}/.pull;
rates=Factor /@ {kp physicalRates[[1]],physicalRates[[2]]/(e d),0,
  physicalRates[[4]]-op physicalRates[[1]]};
mapOK=(Simplify[base[[2]]==x-1] && Simplify[rates=={-vt,vx-(x-1)vt,0,0}]);
formOK=And@@(TrueQ[Factor[#]==0]& /@ {e (dv1/.pull)-one,(dv2/.pull)-two});
zero10=ten[lift[g0]]; diff10=ten[(D[lift[metric],e]/.e->0)-lift[g1]];
thetaErr=Factor[(e d(x-1)2 r)-e (2(x-1))];
rem=lift[g1]-g1;
tx[f_]:=Factor[D[f,vt,vx]/2];
(* On the annulus use coframe x d tau, dx/x, d mu, d phi. This tests
   the leading tensor, including components whose coordinate leading term
   is already smaller than the leading tensor in this frame. *)
scaled[f_]:=f/.{vt->timelike/x,vx->radial*x};
lead=Factor[Limit[scaled[rem]/x,x->Infinity]];
<|"pulled forms exact"->formOK,"lift Jacobian exact"->mapOK,
  "Killing residuals"->zero10,"first-order slope residuals"->diff10,
  "gamma_tau_x, exp(tau)Hs_tau_x, difference"->{tx[g1],tx[lift[g1]],tx[rem]},
  "leading rescaled difference on any tangent vector"->lead,
  "theta-theta finite-e minus linear, divided by exp(-tau)"->thetaErr,
  "xi^r at H+, divided by exp(-tau)"->Factor[(vec[[2]]/.radv->1+e)]|>]
