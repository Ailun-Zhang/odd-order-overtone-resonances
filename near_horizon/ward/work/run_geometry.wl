(* Evaluate with Get in one kernel. Keep linear algebra and compiled list
   functions on one thread. No parallel subkernels are used. *)
SetSystemOptions["ParallelOptions" -> {"MKLThreadNumber" -> 1,
   "ParallelThreadNumber" -> 1}];
With[{dir = DirectoryName[$InputFileName]},
  With[{checks = Get[FileNameJoin[{dir, "geometry.wl"}]]},
    Put[checks, FileNameJoin[{dir, "geometry.out"}]];
    checks]]
