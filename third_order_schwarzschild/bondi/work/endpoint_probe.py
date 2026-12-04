"""Check Laurent orders of the raw, phase-factored cubic source at the two ends."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import numpy as np
from scipy.fft import fft
from phase_source import ring, interval, coefficients
from coupled_metric import write_table


def main():
    rows=[]
    for radius,n,angular in [(.08,60,10),(.13,72,12),(.19,80,12)]:
        source,_=coefficients(ring(0.,radius,n),angular)
        c=fft(source)/n
        for k in range(-7,8):
            value=c[k]/radius**k
            rows.append(dict(boundary="horizon",radius=radius,n=n,power=k,
                             re=value.real,im=value.imag))
    write_table("raw_horizon_laurent.csv",rows)
    print("Horizon coefficients")
    for row in rows[-15:]:
        print(row["power"],complex(row["re"],row["im"]))
    rows=[]
    for s in [.3,.15,.08,.04,.02,.01,.005,.0025,.00125]:
        p=interval(1-1.2*s,1-.8*s,22)
        source,_=coefficients(p,10)
        val=source[11]
        rows.append(dict(sigma=s,re=val.real,im=val.imag))
    write_table("raw_scri_scaling.csv",rows)
    print("Infinity",[(r["sigma"],complex(r["re"],r["im"])) for r in rows])


if __name__ == "__main__":
    main()
