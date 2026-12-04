"""Apply the bilinear radial residue functional to the exported spherical source."""
import numpy as np
import mpmath as mp
from radial_pencil import PrecisionGrid,angular
from pole_table import ROOT,records

def samples(path):
    with path.open(encoding="utf8") as f:
        return np.loadtxt((l for l in f if not l.startswith("#")),delimiter=",",skiprows=1,ndmin=2)

def main():
    mp.mp.dps=46
    maximum=[0.,0.]
    counts=0
    for spin,d in sorted(records().items()):
        path=ROOT/"sources"/f"spin{spin:g}.csv"
        if not path.is_file():continue
        data=samples(path); g=data[:,5]+1j*data[:,6]
        grid=PrecisionGrid(spin,len(g)); W=complex(*d["W3"])
        assert max(abs(complex(v)-u) for v,u in zip(grid.u,data[:,1]+1j*data[:,2]))<3e-13
        c2=angular(spin*W)[1][0]/(4*W**2)
        err=[]
        for n in (0,1):
            w=complex(*(d["w220"] if n==0 else d["w221"]))
            co=grid.weights(mp.mpc(w))
            R=complex(mp.mpc(c2)*mp.fsum(l*mp.mpc(z) for l,z in zip(co,g)))
            ref=complex(*d["overtones"][str(n)]["R"])
            err.append(abs(R/ref-1))
            maximum[n]=max(maximum[n],err[-1])
        print(f"chi={spin:g}  relative errors R0={err[0]:.3e}  R1={err[1]:.3e}")
        counts+=1
    if not counts or maximum[0]>1e-9 or maximum[1]>1e-8:
        raise ValueError(f"Residue comparison exceeds the contour and nodal precision: {maximum}")
    print(f"{counts} source grids; maximum relative errors R0={maximum[0]:.3e}, R1={maximum[1]:.3e}")

if __name__=="__main__":main()
