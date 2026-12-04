"""Restore optional first-party fields and scans at the paths used by the production scripts."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import zipfile

ROOT=Path(__file__).resolve().parent

def index():
    with (ROOT/"intermediates.txt").open(encoding="utf8",newline="") as stream:
        return {r["path"]:r for r in csv.DictReader(stream,delimiter="\t")}

def unpack(row, archive):
    data=archive.read(row["member"])
    if len(data)!=int(row["bytes"]) or hashlib.sha256(data).hexdigest()!=row["sha256"]:
        raise ValueError(f"Stored intermediate failed SHA-256: {row['path']}")
    return data

def read_records(paths):
    """Read a small collection of results, whether loose or still in a distribution ZIP."""
    listing=index()
    result={}
    groups={}
    for path in paths:
        if path in result:continue
        p=ROOT/path
        if p.is_file():result[path]=p.read_bytes()
        else:groups.setdefault(listing[path]["archive"],[]).append(path)
    for name,keys in groups.items():
        with zipfile.ZipFile(ROOT/name) as archive:
            for path in keys:result[path]=unpack(listing[path],archive)
    return result

def restore(area=None,check_only=False):
    groups={}
    for row in index().values():
        if area in (None,row["path"].split("/")[0]):
            groups.setdefault(row["archive"],[]).append(row)
    if not groups:raise ValueError(f"No archived records for {area}")
    count=0
    for name,rows in groups.items():
        with zipfile.ZipFile(ROOT/name) as archive:
            for row in rows:
                data=unpack(row,archive)
                p=(ROOT/row["path"]).resolve()
                if ROOT not in p.parents:raise ValueError(p)
                if p.exists():
                    if hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
                        raise ValueError(f"Local copy differs from the stored result: {row['path']}")
                elif not check_only:
                    p.parent.mkdir(parents=True,exist_ok=True)
                    with NamedTemporaryFile(dir=p.parent,delete=False) as f:
                        temporary=Path(f.name)
                        f.write(data)
                    try:os.replace(temporary,p)
                    finally:temporary.unlink(missing_ok=True)
                count+=1
    print(f"{count} optional records verified"+("." if check_only else " and restored."))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("area",nargs="?",help="top-level study folder (default: all)")
    p.add_argument("--check",action="store_true",help="verify the ZIP members and any restored files without extracting them")
    args=p.parse_args()
    restore(args.area,args.check)
