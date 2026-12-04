(* Run via Get[...] inside a Wolfram kernel or wolframscript -file. *)
Module[{base, poleFile, rows, header, ix, angularFormula, cases, parse, quartic,
        labels, result},
  base = DirectoryName[$InputFileName, 3];
  poleFile = FileNameJoin[{base, "data", "numeric_poles.csv"}];
  rows = StringSplit[#, ","] & /@ (StringTrim /@ StringSplit[Import[poleFile, "Text"], "\n"]);
  header = First[rows];
  ix = AssociationThread[header -> Range[Length[header]]];
  cases = {{2, 0}, {16, 0}, {128, 1}, {512, 1}};
  labels = {"ell", "n", "Kerr A real", "Kerr A imaginary", "Schwarzschild C0"};
  parse[s_] := ToExpression[s <> "`40"];
  angularFormula[l_, c_] := SpheroidalEigenvalue[l, l, I c] - c^2;
  quartic[l_] := With[{i = Sqrt[Pi] Gamma[l+1]/Gamma[l+3/2],
                         j = Sqrt[Pi] Gamma[2l+1]/Gamma[2l+3/2]}, j/(2Pi i^2)];
  result = Table[Module[{l, n, row, w, a},
    {l, n} = test;
    row = SelectFirst[Rest[rows], (#[[ix["chi"]]] == "0.7" &&
                                 #[[ix["ell"]]] == ToString[l] &&
                                 #[[ix["n"]]] == ToString[n]) &];
    w = parse[row[[ix["omega_re"]]]] + I parse[row[[ix["omega_im"]]]];
    a = angularFormula[l, 7w/10];
    {l, n, N[Re[a], 20], N[Im[a], 15], N[quartic[l], 20]}
    ], {test, cases}];
  Print[TableForm[Prepend[result, labels]]];
  result
]
