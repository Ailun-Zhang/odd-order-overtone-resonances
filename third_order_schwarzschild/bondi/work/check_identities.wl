(* Local checks of the inverse metric map, detuning and flux conventions. *)
Clear[r,m,a,s,k,u,f,cap,c,q,qtt,monoc,monob,src,cr,tt,kr];
f=1-2m/r; cap=a-2+6m/r;
cr=cap/(2f^2)(a u[r]/(2r)-k[r])+r k'[r]/f;
tt=-k''[r]-(3r-5m)/(r^2 f)k'[r]+f/r D[cr,r]+((a+2)r+4m)/(2r^3)cr+(a-2)/(2r^2 f)k[r];
kr=(f u'[r]+((a-2)a r^2+6(a-2)m r+24m^2)/(2r^2((a-2)r+6m))u[r]
  -4r^2 f^2 qtt[r]/(a cap));
replace=Table[Derivative[j][k][r]->D[kr,{r,j}],{j,0,2}];
even=Factor[(tt/.replace)-qtt[r]];
monoc=-r qtr[r]/(f s); monob=r/(2f s)(qrr[r]+f^2 monoc/r^2);
low=Together/@{-f/r s monoc-qtr[r],2f/r s monob-f^2/r^2 monoc-qrr[r],
  s^2 (pr[r]/s^2)-pr[r]};
Print["Inverse Einstein residuals ",Join[{even},low]];
w1=(34671099687916346-2739148752912349 I*10)/10^17;
(* Exact decimal inputs, including the mode signs. *)
w0=(3736716844180418-889623156889357 I)/10^16;
drive=2w0-Conjugate[w0]; det=drive-w1;
z=(73204018465387+12452814714762 I)/10^15;
Print["drive, detuning, signed K, d ",N[{drive,det,-I det z,Abs[det]/(-Im[w1])},12]];
Print["late-time Bondi mass and J coefficients ",N[{Abs[w0]^2,2 Re[w0]}/(16 Pi*(-Im[w0])),12]];
