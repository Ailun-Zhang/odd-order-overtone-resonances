(* Independent Regge-Wheeler-gauge reconstruction check for l=2.
   M=1, r>2, positive-frequency sign exp[-I w t], w complex. *)
Begin["SchwarzschildRWCheck`"];
ClearAll["SchwarzschildRWCheck`*"];
f=1-2/r; n=2; la=6; mu=4; cap=mu+6/r;
v=2 f (n^2(n+1)r^3+3n^2 r^2+9n r+9)/(r^3(n r+3)^2);
zpp=Together[((v-w^2) z-f D[f,r] zp)/f^2];
dr[p_]:=Together[D[p,r]+zp D[p,z]+zpp D[p,zp]];
dt[p_]:=-I w p;
kk=((n(n+1)r^2+3n r+6)z)/(r^2(n r+3))+f zp;
rr=Together[(r dr[kk]+(n+3/r)/f ((n+1)z/r-kk))/f];
tt=Together[f^2 rr];
tr=Together[2 r^2/la dt[dr[kk]+(r-3)/(r^2 f)kk-f rr/r]];
res={
  2 r/la(kk+2 f/cap(f rr-r dr[kk]))-z,
  -dr[dr[kk]]-(3r-5)/(r^2 f) dr[kk]+f/r dr[rr]+((la+2)r+4)/(2r^3)rr+mu/(2r^2 f)kk,
  dt[dr[kk]]+(r-3)/(r^2 f)dt[kk]-f/r dt[rr]-la/(2r^2)tr,
  -dt[dt[kk]]+(r-1)f/r^2 dr[kk]+2f/r dt[tr]-f/r dr[tt]+(la r+4)/(2r^3)tt-f^2/r^2 rr-mu f/(2r^2)kk,
  dt[rr]-dr[tr]+dt[kk]/f-2/(r^2 f)tr,
  -dt[tr]+dr[tt]-f dr[kk]-(r-1)/(r^2 f)tt+(r-1)f/r^2 rr,
  -dt[dt[rr]]+2 dt[dr[tr]]-dr[dr[tt]]-dt[dt[kk]]/f+f dr[dr[kk]]+2(r-1)/(r^2 f)dt[tr]-(r-3)/(r^2 f)dr[tt]-(r-1)f/r^2 dr[rr]+2(r-1)/r^2 dr[kk]+(la r^2-2(2+la)r+4)/(2r^4 f^2)tt-(la r^2-2mu r-4)/(2r^4)rr,
  tt/f-f rr};
With[{answer=Together /@ res}, End[]; answer]

