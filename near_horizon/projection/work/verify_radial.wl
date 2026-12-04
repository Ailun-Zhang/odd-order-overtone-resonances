(* Generic s,m,p; p=1/2-I delta, delta real positive. Radius z=1+y>1.
   Remove the rms frequency offset in tau' before interpreting the Lie identity.
   Algebra is carried out away from the Frobenius and MST denominators. *)
Module[{p,s,m,eta,z,a,b1,c0,ap,n,y,q,h,dh,dw,b0,k,poly,ell,l,t,
        db,dc,j,op,src,res={},jprime,ejump,btest,lead,g,weight,rule},
 y=z-1; a=s-p+I m; b1=2(1-s)-2 I m; c0=-a (a-1+b1);
 ap=7m+2m (s^2+m^2)/(p (p-1))-2I (2p-1)(1-eta);
 Do[
   q=p+n; h=q+I m; dh=eta q; dw=-I q/2; b0=1-s-h;
   k=Factor[-c0/b0-a]; poly=1+k*y/z;
   db=-dh-4I(dw+m/2)y-2I m y^2;
   dc=I(4s-2)(dw+m/2)-(ap-m)dw+I(4s-2)m*y;
   ell=-(1+k)(-2I m a+I(4s-2)m)/(2a+b1);
   l=(2-eta)q;
   t=(dh(a+k)-(dc/.z->1))/b0-ell-l;
   op[f_]:=y*z*(D[f,{z,2}]+2a/z D[f,z]+a(a-1)/z^2*f)
            +(b0+b1*y)*(D[f,z]+a/z*f)+c0*f;
   src=db*(D[poly,z]+a/z*poly)+dc*poly;
   AppendTo[res,{n,Factor[op[poly]],Factor[op[l*Log[z]*poly+ell*y+t*y/z]+src]}],
   {n,0,1}];
 (* Degree-one beta polynomial with the exponent analytically continued. *)
 btest=Factor[1-(j+2p)/j*j/(j+2p)];
 <|"radial residuals {rung, leading, first}"->res,"scalar beta cancellation"->btest|>
]
