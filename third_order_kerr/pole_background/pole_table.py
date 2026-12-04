"""Read the first-overtone pole and regular part of the spherical strain at the cubic drive."""
import cmath
import csv
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def records():
    result={}
    with (ROOT/"selected.csv").open(encoding='utf8',newline='') as stream:
        selected=list(csv.DictReader(stream))
    for row in selected:
        path=ROOT/"records"/row["record"]
        d=json.loads(path.read_text(encoding="utf8"))
        if float(row["chi"])!=d["chi"] or d["chi"] in result:raise ValueError("Inconsistent pole index")
        result[d["chi"]]=d
    return result

def values(d):
    z=complex(*d["Z_W3_native"][0])
    r1=complex(*d["R"][0]);r0=complex(*d["overtones"]["0"]["R"])
    delta=complex(*d["Delta"]); pole=r1/complex(*d["Delta_p"])
    regular=z-pole
    eps=math.sqrt(1-d["chi"]**2)
    rho=(r1/r0)*(eps/(2*(1+eps)))/delta
    return (d["chi"],pole.real,pole.imag,regular.real,regular.imag,abs(pole/z),abs(rho),math.degrees(cmath.phase(rho)))

def main():
    print("chi  pole_re  pole_im  regular_re  regular_im  |pole/z_native|  |rho|  arg(rho) [deg]")
    for _,d in sorted(records().items()):
        print("  ".join(f"{v:.10g}" for v in values(d)))

if __name__=="__main__":main()
