(* Call runPrecision[radius,nodes] after Get. One kernel, one file per run. *)
SetSystemOptions["ParallelOptions" -> {"MKLThreadNumber" -> 1,
   "ParallelThreadNumber" -> 1}];
precisionDirectory = DirectoryName[$InputFileName];
Get[FileNameJoin[{precisionDirectory, "precision.wl"}]];
runPrecision[rad_Integer, n_Integer] := Module[{rows = auditPrecision[rad,n]},
   If[!MatrixQ[rows[[All,4;;]], NumericQ], Return[$Failed]];
   Put[rows, FileNameJoin[{precisionDirectory,
       "precision_"<>ToString[rad]<>"_"<>ToString[n]<>".out"}]];
   rows]
