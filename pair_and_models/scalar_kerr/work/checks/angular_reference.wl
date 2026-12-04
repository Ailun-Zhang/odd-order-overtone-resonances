(* Independent spheroidal angular eigenvalues at the actual finite-spin poles/drives.
   Mathematica's gamma^2(1-mu^2) convention gives A(c)=lambda(I c)-c^2. *)
Module[{root, data, records, selected, out, chi, ell, freq, c, aRef, vals},
  root = DirectoryName[$InputFileName,3];
  data = Import[FileNameJoin[{root,"data","physical_response.csv"}],"CSV"];
  records = AssociationThread[First[data],#]& /@ Rest[data];
  selected = Select[records,MemberQ[{0.,.5,.7,.9,.99,.999},N[#["a"]]]&];
  vals = Reap[Do[
      chi = r["a"]; ell = Round[r["m"]];
      freq = r[f<>"_re"] + I r[f<>"_im"];
      c = Rationalize[chi,0] Rationalize[freq,0];
      aRef = N[SpheroidalEigenvalue[ell,ell,I c]-c^2,32];
      Sow[{ell,chi,f,N[Re[freq]],N[Im[freq]],N[Re[aRef]],N[Im[aRef]]}],
      {r, selected},{f, {"omega_n","omega_c"}}]][[2,1]];
  out = FileNameJoin[{root,"data","angular_wolfram.csv"}];
  Export[out,Prepend[vals,{"m","chi","frequency","omega_re","omega_im","A_ref_re","A_ref_im"}],"CSV"];
  {Length[vals],out}
]
