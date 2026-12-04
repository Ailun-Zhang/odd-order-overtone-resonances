(* Offline Wolfram Language check of angular weights and matching coefficients. *)
ClearAll["Global`*"];
s = -2;
out = OpenWrite[FileNameJoin[{DirectoryName[DirectoryName[$InputFileName]], "data",
                   "wolfram_verification.txt"}]];
record[expr_] := WriteString[out, ToString[expr, InputForm], "\n"];
weight[ell_, m_] := Module[{ls = Range[Max[2, Abs[m]], 24], x, d0, links, mat},
   d0 = -s m/(ls (ls + 1));
   links = Map[Sqrt[(#^2-m^2) (#^2-s^2)/(4 #^2-1)]/# &, Rest[ls]];
   x = DiagonalMatrix[d0] + DiagonalMatrix[links, 1] + DiagonalMatrix[links, -1];
   mat = DiagonalMatrix[ls (ls+1)-s (s+1)] + s m x-(m/2)^2 x.x;
   Sort[Eigenvalues[N[mat[[;;-2, ;;-2]], 45]]][[ell-First[ls]+1]]];
Do[With[{av = weight[p[[1]], p[[2]]]},
   record[{p, N[av, 17], N[Sqrt[7 p[[2]]^2/4-(s+1/2)^2-av], 17]}]],
   {p, {{2,2},{3,3},{4,4},{3,2},{4,2}}}];
d = Sqrt[7-(s+1/2)^2-weight[2, 2]];
pole = (Gamma[2 I d]/Gamma[-2 I d])^2 (-4 I)^(-2 I d) *
       Product[Gamma[1/2+t-2I-I d]/Gamma[1/2+t-2I+I d], {t, {s,-s}}];
k[n_] := I (-1)^n pole/(n! Gamma[2 I d-n]);
record["First order complex coefficients of eps^(-2 I delta) in nu_n"];
record[N[Table[k[n],{n,0,3}],12]];
Scan[(With[{amp = k[0]+k[#[[1]]]-k[#[[3]]], cc = k[#[[2]]]},
  record[{"amplitude bounds", #[[3]], N[{Abs[Abs[amp]-Abs[cc]],Abs[amp]+Abs[cc]}/2,12]}]]) &,
  {{0,0,1},{1,0,2},{1,1,3}}];
lead[n_] := m0/2 - ep (del + I (n+1/2))/2;
record[{"cubic leading residual", FullSimplify[
  lead[a]+lead[b]-Conjugate[lead[c]]-lead[a+b+c+1],
  Element[{a,b,c}, Integers] && Element[{m0,del,ep},Reals]]}];
Close[out];
