(* P4e: second-order sphere area from h1 (m=0 part): A2 = oint sqrt(q0)[(1/4) tr h tr hbar - (1/2) tr(h hbar)], IRG, on-ladder *)
Get["p4_lib.wl"];
nG = 32; grd = NIntegrate`GaussRuleData[nG, prec]; uN = 2 grd[[1]] - 1; wN = 2 grd[[2]];
b1 = 0.4778857525390530`40 I;
A2[xv_] := Module[{sv = s0V, r0, r1, acc = 0},
  {r0, r1} = R1vals[xv, sv];
  Do[
    tv = ArcCos[uN[[k]]];
    hA = fieldData[fA[xv, tv, sv, r0, r1, S1f[tv], S1pf[tv]], sv, 2][[1]];
    hB = fieldData[fB[xv, tv, Conjugate[sv], Conjugate[r0], Conjugate[r1], S1f[Pi - tv], -S1pf[Pi - tv]], Conjugate[sv], -2][[1]];
    h = hA + b1 Conjugate[hB];
    g0n = bg[xv, tv][[1]]; q = g0n[[3 ;; 4, 3 ;; 4]]; qi = Inverse[q];
    hs = h[[3 ;; 4, 3 ;; 4]]; hsc = Conjugate[hs];
    val = Sqrt[Det[q]] ((1/4) Tr[qi.hs] Tr[qi.hsc] - (1/2) Tr[qi.hs.qi.hsc]);
    acc += wN[[k]] val/Sin[tv], {k, 1, nG}];
  2 Pi acc];
str = OpenWrite["p4e_out.txt"];
Do[a1 = A2[SetPrecision[xx, prec]]; a2 = A2[SetPrecision[xx 11/10, prec]];
  WriteString[str, "x=", xx, "  A2=", N[Re[a1], 10], "  x*A2=", N[Re[xx a1], 10], "  slope dA2/dx ~ ", N[Re[(a2 - a1)/(xx/10)], 6], "\n"], {xx, {100, 1000, 10000}}];
Close[str];
