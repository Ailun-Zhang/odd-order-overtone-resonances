(* Wolfram Language checks for the bare derivative vertex. *)
Clear[dt, x, xp, z, s, r, s1];
z = (Cosh[dt] + Sinh[x] Sinh[xp])/(Cosh[x] Cosh[xp]);
s1 = -3/2 - I r;
checks = {
  FullSimplify[(D[z, dt]^2-D[z, x]^2) Cosh[x]^2-(z^2-1),
    Assumptions -> Element[{dt, x, xp}, Reals]],
  FullSimplify[(D[z, {dt, 2}]-D[z, {x, 2}]) Cosh[x]^2-2 z,
    Assumptions -> Element[{dt, x, xp}, Reals]],
  FullSimplify[FunctionExpand[Beta[3/2, s]/Beta[3/2, s+1]]-(s+3/2)/s,
    Assumptions -> s > 0],
  FullSimplify[(((s+3/2)/s)/(2 s + 3)-1/(2 s)) /. s -> s1,
    Assumptions -> r > 0]
};
Print[checks];
If[checks === {0, 0, 0, 0}, Exit[0], Exit[1]]
