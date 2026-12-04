"""Check full and sector-deleted target sources against the MP Bianchi equations."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from solve import write
import numpy as np
from split_source import raw_pieces, NAMES, DRIVE, projections
from phase_source import interval
from verify import bianchi


def run(r0, n, angular):
    y0 = 1-2/r0
    width = min(.085,y0/4,(1-y0)/4)
    grid = interval(y0-width,y0+width,n)
    center = n//2
    fields = []
    def point_constraints(g, u, weights, tensor):
        q = projections(g.r,u,weights,tensor,2,2)
        dq = {k:g.dr(DRIVE,v)[center] for k,v in q.items()}
        fields.append(({k:v[center] for k,v in q.items()},dq))
        return 0.
    raw_pieces(grid,angular,check_total=True,projector=point_constraints)
    names = NAMES+["unsplit"]
    out = []
    for label, idx in [(name,[j]) for j,name in enumerate(names)]+[
            ("omit_00_10",[j for j,name in enumerate(NAMES) if name not in ("00","10")])]:
        q,dq = [{k:sum(fields[j][i][k] for j in idx) for k in fields[0][i]} for i in (0,1)]
        ab,rel=bianchi(r0,2,DRIVE,q,dq)
        out.append(dict(r=r0,order=n,angular=angular,component=label,abs_residual=ab,
                        relative_residual=rel))
    return out


if __name__=="__main__":
    rows = [d for r in (3.25,4.,6.5) for n,a in ((24,10),(32,12)) for d in run(r,n,a)]
    write("volume_bianchi.csv",rows)
    for d in rows:
        if d["r"]==4. and d["order"]==32:
            print(d["component"],d["relative_residual"],d["abs_residual"])

