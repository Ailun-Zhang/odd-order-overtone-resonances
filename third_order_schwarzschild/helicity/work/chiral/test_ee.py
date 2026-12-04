import sys, numpy as np
from second import SectorSolve
import mixed_inputs as MI
from phase_source import Grid
# compare with existing EE data: binary_field gives raw master (/6 convention) at arbitrary y
for pair, secs, tag in [((("E","0"),("E","0")), [(4,"even")], "00"),
                        ((("E","0"),("E","c0")), [(2,"even"),(3,"odd"),(4,"even")], "0c0")]:
    S = SectorSolve(*pair, secs, angle=float(sys.argv[1]) if len(sys.argv)>1 else 60.)
    y = 1-S.sigma
    sel = (abs(y) > .05) & (abs(1-y) > .05)
    for sec in secs:
        mine = S.raw_at_nodes(sec)[sel]
        g = Grid(y[sel], lambda v: v)
        ref = MI.binary_field(tag, sec[0], g)[0]
        print(tag, sec, "checks", S.solution[sec]["checks"], "hneg", np.round(S.solution[sec]["hneg"],12))
        print("   max|mine-ref|", np.max(abs(mine-ref)), "max|ref|", np.max(abs(ref)), "ratio mid", mine[len(mine)//2]/ref[len(ref)//2])
