"""Each invocation uses a single serial process. Files are named by experiment.
Grid 0 is an exact two-ended parent. Grid 1 removes the reflected pole
connection, using separate ingoing and outgoing bulk representatives.
Grid 2 varies the join, quadratures and outer continuation.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse,time
from neutral import run,HERE

def main():
    p=argparse.ArgumentParser()
    p.add_argument("grid",type=int,choices=(0,1,2,3))
    p.add_argument("eps",type=float,nargs="+")
    args=p.parse_args()
    for e in args.eps:
        j=args.grid
        junction=(1.5,1.5,1+e**.5,1+1.7*e**.5)[j]
        configs=((14,28,"pole",18.,120.,6,48.),(14,28,"smooth",18.,120.,6,48.),
                 (18,36,"smooth",26.,133.,7,68.),(18,36,"pole",26.,133.,7,68.))
        n,na,tag,cut,angle,order,depth=configs[j]
        t=time.monotonic()
        run(e,n,na,tag,cut,junction,angle,order,depth,"neutral_%d_%.8f.csv"%(j,e))
        print("elapsed seconds",time.monotonic()-t,flush=True)

if __name__=="__main__":
    main()
