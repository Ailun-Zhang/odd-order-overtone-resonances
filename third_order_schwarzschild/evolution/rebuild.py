"""Reproduce the Schwarzschild histories or check an existing collection of files.

primary rebuilds the two physical mesh solutions from the reduced coefficients and
compares the 15 refits. diagnostics also runs the controls, impulse projections,
alternative windows and mesh variations. Both write inside generated/evolution.
plan prints every command without running any solver. verify checks a data directory.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import zipfile

STUDY=Path(__file__).resolve().parent
ROOT=STUDY.parents[1]
SCRATCH=ROOT/"generated/evolution"
WORKING=SCRATCH/"third_order_schwarzschild/evolution"

def table(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))

def raw_hash(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def content_hash(path):
    """Ignore ZIP container metadata, text newline conventions and PNG metadata."""
    h=hashlib.sha256()
    if path.suffix==".npz":
        with zipfile.ZipFile(path) as z:
            for key in sorted(z.namelist()):
                raw=z.read(key)
                h.update(key.encode()+b"\0"+len(raw).to_bytes(8,"little"))
                h.update(raw)
    elif path.suffix==".png":
        from PIL import Image
        with Image.open(path) as im:
            h.update(str(im.size).encode()+b"\0"+im.convert("RGBA").tobytes())
    else:h.update(path.read_text(encoding="utf-8-sig").encode())
    return h.hexdigest()

def verify(directory,primary_only=False):
    count=equivalent=0
    for r in table(STUDY/"file_digests.txt"):
        if r["stage"]=="external":continue
        if primary_only and r["file"] not in primary_outputs():continue
        p=directory/r["file"]
        if not p.is_file():raise SystemExit(f"Missing {p}")
        if raw_hash(p)==r["sha256"]:count+=1
        elif content_hash(p)==r["content_sha256"]:equivalent+=1
        else:raise SystemExit(f"Digest mismatch in {p.name}. Compare the refit and numerical convergence before using this rerun.")
    print(f"Verified {count} byte-identical and {equivalent} content-identical evolution files.")

def primary_outputs():
    jobs=table(STUDY/"replay_jobs.txt")
    return {n for r in jobs if r["stage"]=="primary" for n in r["outputs"].split()}

def validate_plan(jobs):
    """Check named file inputs in execution order and account for all archived outputs."""
    available={p.name for p in (STUDY/"data").iterdir() if p.is_file()}
    available.add("causal_cascade_published_ratios.csv")  # supplied separately for the catalog control
    for row in jobs:
        if not (STUDY/"work"/(row["program"]+".py")).is_file():raise ValueError(row["program"])
        for arg in shlex.split(row["arguments"]):
            if arg.endswith((".npz",".csv",".json")) and Path(arg).name not in available:
                raise ValueError(f"Missing prerequisite for {row['program']}: {arg}")
        available.update(row["outputs"].split())
    missing={r["file"] for r in table(STUDY/"file_digests.txt")}-available
    if missing:raise ValueError(f"No input or producing stage for {sorted(missing)}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","primary","diagnostics","verify"))
    p.add_argument("--data",type=Path,default=WORKING/"data",help="directory to verify")
    p.add_argument("--primary-only",action="store_true",help="verify the four primary source and waveform files")
    args=p.parse_args()
    if args.action=="verify":
        verify(args.data,args.primary_only)
        return
    jobs=table(STUDY/"replay_jobs.txt")
    validate_plan(jobs)
    if args.action=="primary":jobs=[r for r in jobs if r["stage"]=="primary"]
    if args.action=="plan":
        for r in jobs:print(f"{r['stage']:9s} python -B work/{r['program']}.py {r['arguments']}")
        return
    external=ROOT/"external_data/quadratic/QuadraticRatio.csv"
    if args.action=="diagnostics" and not external.is_file():
        raise SystemExit("The catalog control needs QuadraticRatio.csv. From the release root run python fetch_data.py quadratic.")
    WORKING.mkdir(parents=True,exist_ok=True)
    shutil.copytree(STUDY,WORKING,dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    shutil.copyfile(ROOT/"release_runtime.py",SCRATCH/"release_runtime.py")
    if args.action=="diagnostics":
        shutil.copyfile(external,WORKING/"data/causal_cascade_published_ratios.csv")
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",MPLBACKEND="Agg")
    for r in jobs:
        script=WORKING/"work"/(r["program"]+".py")
        subprocess.run([sys.executable,"-B",str(script),*shlex.split(r["arguments"])],cwd=WORKING,env=env,check=True)
        for output in r["outputs"].split():
            if not (WORKING/"data"/output).is_file():raise FileNotFoundError(output)
    print("Completed",args.action,"in",WORKING.relative_to(ROOT))
if __name__=="__main__":main()
