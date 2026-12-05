"""Reassemble the mean of the two lateral solutions for every tabulated resolution."""
import csv
import json
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent

@lru_cache(None)
def record(name):
    return json.loads((HERE/"records"/name).read_text(encoding="utf8"))

def check(rebuild_path=None):
    adopted={r["chi"]:r for r in csv.DictReader((HERE/"adopted.csv").read_text().splitlines())}
    matched=set()
    rows=list(csv.DictReader((HERE/"ladder.csv").read_text().splitlines()))
    for row in rows:
        n,j=(record(row[k])["channels"] for k in ("native","lip"))
        z=sum((1 if k[0]==k[1] else 2)*(complex(*n[k][2])+complex(*j[k][2])/2) for k in n)
        if abs(z-complex(float(row["real"]),float(row["imag"])))>2e-13:
            raise ValueError(f"Channel sum differs for {row['native']}")
        if int(row["adopted"]):
            a=adopted[row["chi"]]
            for component,value in (("real",z.real),("imag",z.imag)):
                d=Decimal(a[component])
                if abs(value-float(d))>float(Decimal(1).scaleb(d.as_tuple().exponent))/2+2e-14:
                    raise ValueError(f"Adopted {component} differs at spin {row['chi']}")
            matched.add(row["chi"])
    if matched!={s for s,a in adopted.items() if a["evidence"]=="matched"}:
        raise ValueError("Adoption flags disagree between the ladder and the index")
    if (HERE/"records/spin0_bondi.json").is_file():
        zero=next(a for s,a in adopted.items() if float(s)==0)
        b=record("spin0_bondi.json")
        if abs(sum(complex(*v) for v in b["components"].values())-complex(*b["total"]))>5e-12:
            raise ValueError("Bondi decomposition differs from its separately solved total")
        green=record("spin0_green.json")
        if abs(complex(float(green["z_re"]),float(green["z_im"]))-complex(float(zero["real"]),float(zero["imag"])))>float(zero["error"]):
            raise ValueError("Schwarzschild Green-function value differs from the adopted zero-spin coupling")
    print(f"{len(rows)} resolution and lip combinations checked; {len(matched)} adopted Kerr values reproduced.")
    from budget_check import verify
    verify(rebuild_path=rebuild_path)
    for row in adopted.values():
        if row["evidence"].startswith("awaiting"):print("Pending numerical record for spin",row["chi"])

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild',type=Path,help='Write the independently reconstructed Table S25 error budget to this file')
    check(parser.parse_args().rebuild)
