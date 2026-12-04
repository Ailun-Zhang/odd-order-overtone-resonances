"""Reproduce the spectral search of S2 from small records, or regenerate its full tables."""
import argparse
import csv
from collections import Counter
import gzip
import hashlib
import itertools
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = HERE / "continued_fractions"
DATA = STUDY / "data"
SUMMARY = DATA / "branch_summary"
DEST = ROOT / "generated/atlas"
FORMS = ("++", "+-", "+++", "++-", "+--")

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def numeric_sha256(path, registry=False):
    """Hash the ordered numerical rows independently of gzip timestamps or CSV formatting."""
    import numpy as np
    import pandas as pd
    names = (("product_id","form_code","m","a","b","c","triangle_mask","magnetic_mask") if registry else
             ("product_id","target_id","delta_re","delta_im","q","positive_target_id"))
    dtype = np.dtype([(k,"<i4" if registry or "id" in k else "<f8") for k in names])
    digest = hashlib.sha256()
    count = 0
    for chunk in pd.read_csv(path, chunksize=50000, float_precision="round_trip"):
        if tuple(chunk.columns) != names:
            raise ValueError(f"Unexpected nearest-pole columns in {path.name}")
        values = np.empty(len(chunk), dtype=dtype)
        for key in names:
            values[key] = chunk[key].to_numpy()
            if not registry and "id" not in key:
                arr = values[key]
                arr[arr == 0] = 0.0
        digest.update(values.tobytes())
        count += len(chunk)
    return count, digest.hexdigest()

def counts_by_m(modes):
    """Magnetic multiplicities for unordered factors of each sign, with replacement."""
    parents = Counter(int(r["m"]) for r in modes if int(r["l"]) <= 4)
    def sums(order):
        counts = Counter()
        for group in itertools.combinations_with_replacement(sorted(parents),order):
            weight = math.prod(math.comb(parents[m]+k-1,k) for m,k in Counter(group).items())
            counts[sum(group)] += weight
        return counts
    counts = Counter()
    for form in FORMS:
        for a, na in sums(form.count("+")).items():
            for b, nb in sums(form.count("-")).items():
                if a-b in (0,2,4):
                    counts[a-b] += na*nb
    targets = Counter(int(r["m"]) for r in modes)
    comparisons = sum(n*(targets[m]+targets[-m]) for m,n in counts.items())
    return sum(parents.values()), sum(counts.values()), comparisons

def check():
    primary = rows(DATA/"atlas_coverage.csv")
    extended = rows(SUMMARY/"coverage.csv")
    modes = rows(DATA/"atlas_modes.csv")
    index = index_rows()
    files = {r["file"]:r for r in index}
    assert len(files)==len(index)
    grid = [float(r["chi"]) for r in primary]
    for name, coverage in (("primary",primary),("extended",extended)):
        assert [float(r["chi"]) for r in coverage] == grid
        for row in coverage:
            item=files[row["filename"]]
            assert int(item["rows"])==int(row["finite_product_rows"])==int(row["products_with_allowed_target"])
    small = counts_by_m([r for r in modes if r["family"]=="Sch"])
    full = counts_by_m(modes)
    threshold = min(float(r["chi"]) for r in primary if int(r["parents"])==full[0])
    low = sum(x<threshold for x in grid[:-1])
    high = len(grid)-1-low
    for row in primary:
        expected = small if float(row["chi"])<threshold else full
        assert (int(row["parents"]),int(row["finite_product_rows"]))==expected[:2]
    assert all((int(r["parents"]),int(r["finite_product_rows"]))==full[:2] for r in extended)
    # Three directly solved interior spectra divide each main-grid interval into four.
    subintervals = 4
    base = subintervals*(low*small[2]+high*full[2])
    extra = subintervals*low*(full[2]-small[2])
    p_rows = sum(int(r["finite_product_rows"]) for r in primary)
    x_rows = sum(int(r["finite_product_rows"]) for r in extended)
    candidates = rows(DATA/"atlas_accidental_refined.csv")
    additional = rows(SUMMARY/"accidental_refined.csv")
    assert all(r["status"]=="ok" and float(r["q_direct"])>0 for r in candidates+additional)
    ids=[(r["lo"],r["hi"],r["product_id"],r["target_id"]) for r in candidates+additional]
    assert len(set(ids)) == len(ids)
    print(f"{full[0]} parent tracks, {len(grid)} spins, {p_rows:,} primary rows; {x_rows:,} branch-extended rows")
    print(f"{len(files)} distinct spin files, {len(primary)+len(extended)-len(files)} shared")
    print(f"Screened {base:,} + {extra:,} = {base+extra:,} interval/pair combinations")
    print(f"Refined {len(candidates):,} + {len(additional):,} = {len(ids):,} retained intervals")
    best=min(candidates+additional,key=lambda r:float(r["q_direct"]))
    print(f"Smallest in retained boxes: {best['product']} -> {best['target']}, spin {float(best['chi_direct']):.12f}, d={float(best['q_direct']):.9g}")
    for r in rows(DATA/"ode_near_misses.csv"):
        print(f"{r['selection']:24s}  product {r['product_id']:>6}  target {r['target_id']:>3}  spin {float(r['chi']):.12f}  d={float(r['q_CF']):.9g}")
    poles=rows(DATA/"zdm_leading_matches.csv")
    form_counts=Counter(r["form"] for r in poles)
    for r in rows(DATA/"zdm_leading_counts.csv"):
        assert form_counts[r["form"]]==int(r["leading_matches"])
    angular={(r["l"],r["m"]):float(r["delta_im"]) for r in rows(DATA/"extremal_angular.csv")}
    for r in poles:
        a,b,c,t=(tuple(r[k].split(":")) for k in ("mode_a","mode_b","mode_c","target"))
        assert r["form"]=="++-" and angular[c[:2]]==0
        assert any(u[:2]==t[:2] and v[:2]==c[:2] for u,v in ((a,b),(b,a)))
        assert int(t[2])==1+sum(int(s[2]) for s in (a,b,c))
    print(f"Leading pole identities: {sum(form_counts.values())}, all ++-; even-order matches 0")
    families()

def families():
    root=HERE/"ladder/data"
    tracked=rows(root/"selection_poles.csv")
    poles={(float(r["chi"]),int(r["ell"]),int(r["m"]),int(r["n"])):complex(float(r["re"]),float(r["im"])) for r in tracked}
    for chi in (.7,.9,.99):
        target=poles[chi,2,2,1]
        vals=[]
        for ell,m in ((2,0),(3,3)):
            w=poles[chi,ell,m,0]
            vals.append(abs(poles[chi,2,2,0]+w-w.conjugate()-target)/(-target.imag))
        print(f"Two families, spin {chi:g}: damped (2,0) {vals[0]:.6g}; principal (3,3) {vals[1]:.6g}")
    search=rows(root/"selection_products.csv")
    for r in search:
        if int(r["rank_in_search"])==1:
            print(f"ell={r['ell']} order={r['order']} spin={float(r['chi']):g}  (unconjugated, conjugated n=1)={r['product']}  target {r['target_n']}  d={float(r['d']):.8g}")
    for chi in (0,.7,.9,.99,.999):
        named={int(r["target_n"]):float(r["q"]) for r in rows(DATA/"named_detunings.csv") if float(r["chi"])==chi}
        print(f"Mixed cubics into n=2,3 at spin {chi:g}: {named[2]:.6g}, {named[3]:.6g}")
    deep=min((r for r in rows(DATA/"deep_quadratic_winners.csv") if r["product_id"]=="1553"),key=lambda r:float(r["eps"]))
    print(f"Supplementary quadratic, epsilon={deep['eps']}: Im C1={float(deep['Im_C1']):.11g}, Re C2={float(deep['Re_C2_eff']):.9g}, d={float(deep['q']):.9g}")

def index_rows():
    with (HERE/"atlas_files.txt").open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))

def verify(directory):
    raw=equivalent=0
    for item in index_rows():
        p=directory/item["file"]
        if not p.is_file():raise SystemExit(f"Missing {p}. Use regenerate or supply the archived data directory.")
        if sha256(p)==item["sha256"]:
            raw+=1
        else:
            count,digest=numeric_sha256(p)
            if digest!=item["numeric_sha256"] or count!=int(item["rows"]):
                raise SystemExit(f"Numerical digest mismatch: {item['file']}")
            equivalent+=1
    print(f"Verified {raw} byte-identical files and {equivalent} numerically identical encodings.")
    with (HERE/"product_dictionary.txt").open(encoding="utf8",newline="") as f:
        item=next(csv.DictReader(f,delimiter="\t"))
    p=directory/item["file"]
    if sha256(p)!=item["sha256"] and numeric_sha256(p,registry=True)!=(int(item["rows"]),item["numeric_sha256"]):
        raise SystemExit("Product dictionary differs from the recorded table")
    print(f"Verified the {int(item['rows']):,}-entry product dictionary.")

def regenerate(directory):
    directory.mkdir(parents=True,exist_ok=True)
    # The original programs read these final QNM tracks and branch extensions.
    for pattern in ("qnm_*.csv","spin_grid.csv","branch_extended_tracks.csv"):
        for p in DATA.glob(pattern):
            shutil.copyfile(p,directory/p.name)
    env=dict(os.environ,KERR_ATLAS_DATA=str(directory.resolve()),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    for script in ("build_atlas.py","full_window.py"):
        subprocess.run([sys.executable,"-B",str(STUDY/"work/atlas"/script)],env=env,check=True)
    verify(directory)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","regenerate","verify"))
    parser.add_argument("--data",type=Path,default=DEST,help="directory containing the two editions' spin files")
    args=parser.parse_args()
    if args.action=="check":check()
    elif args.action=="verify":verify(args.data)
    else:regenerate(args.data)
