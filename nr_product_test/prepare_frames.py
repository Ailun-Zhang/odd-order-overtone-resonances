"""Prepare one simulation's three remnant-frame strains for the S12 regression."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROGRAMS = ROOT / "overtone_fits/calibration/work"
ACQUISITION = HERE / "acquisition/work/acquisition"

def run(script, *args, cwd=ROOT):
    subprocess.run([sys.executable, "-B", str(script), *map(str,args)], cwd=cwd, check=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulation", help="Example: 0001 or 0305")
    parser.add_argument("--primary-only",action="store_true")
    args = parser.parse_args()
    sys.path.insert(0,str(HERE/"regression/work"))
    from common import SIMS
    tag = args.simulation
    if tag not in SIMS:
        parser.error("Known simulations are "+", ".join(sorted(SIMS)))
    group = "sxs-"+tag
    checked = subprocess.run([sys.executable,"-B",str(ROOT/"fetch_data.py"),group,"--check"])
    if checked.returncode:
        raise SystemExit(f"Acquire inputs with python fetch_data.py {group} from the release root")
    (PROGRAMS/"data").mkdir(exist_ok=True)
    _, primary, variants, _ = SIMS[tag]
    for frame in [primary]+([] if args.primary_only else variants):
        lev = next(x for x in frame.split("_") if x.startswith("Lev"))
        radius = next(x.split(".")[0] for x in frame.split("_") if x.startswith("R0"))
        if tag=="0305":
            code = "import decode; decode.OUT.mkdir(parents=True,exist_ok=True); decode.variant(int(__import__('sys').argv[1]),__import__('sys').argv[2])"
            subprocess.run([sys.executable,"-B","-c",code,lev[3:],radius],cwd=ACQUISITION,check=True)
            run(ACQUISITION/"superrest.py","--lev",lev[3:],"--radius",radius)
            run(PROGRAMS/"s5_superrest_all_modes.py",lev[3:],radius)
        else:
            run(PROGRAMS/"s7_superrest_extcce.py",tag,lev,radius)
        if not (PROGRAMS/"data"/frame).is_file():
            raise SystemExit(f"Frame preparation did not produce {frame}")
        print(frame)
if __name__=="__main__":
    main()
