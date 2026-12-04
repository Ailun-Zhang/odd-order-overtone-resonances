"""Fetch only the requested public inputs and verify their released SHA-256 digests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
import zlib

ROOT = Path(__file__).resolve().parent

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def acquire(row, versions):
    target = ROOT / row["path"]
    if target.exists() and sha(target)==row["sha256"]:
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    headers = {"Accept-Encoding":"identity", "User-Agent":"Ringdown-reproduction/1"}
    url = row["url"]
    if row["record"]:
        record = row["record"]
        if record not in versions:
            with urlopen(Request("https://zenodo.org/api/records/"+record,headers=headers),timeout=90) as r:
                info = json.load(r)
            meta = info["metadata"]
            print(f"Zenodo {record} rights: {meta.get('license') or meta.get('rights')}")
            versions[record] = {f["key"]:f["links"]["self"] for f in info["files"]}
        url = versions[record][row["key"]]
    if row["byte_range"]:
        headers["Range"] = "bytes=" + row["byte_range"]
    decoder = zlib.decompressobj(-15) if row["encoding"]=="deflate" else None
    temp = None
    try:
        with urlopen(Request(url,headers=headers),timeout=120) as response, NamedTemporaryFile(dir=target.parent,delete=False) as out:
            temp = Path(out.name)
            if row["byte_range"] and (response.status!=206 or not response.headers.get("Content-Range","").startswith("bytes "+row["byte_range"]+"/")):
                raise ValueError("Archive server did not return the requested ZIP member range")
            for chunk in iter(lambda:response.read(1<<18),b""):
                out.write(decoder.decompress(chunk) if decoder else chunk)
            if decoder:
                out.write(decoder.flush())
                if not decoder.eof:
                    raise ValueError("Truncated compressed ZIP member")
        if sha(temp)!=row["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {target.name}; check the archive version")
        temp.replace(target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",nargs="?")
    parser.add_argument("--list",action="store_true")
    parser.add_argument("--check",action="store_true",help="Verify local inputs without downloading")
    args=parser.parse_args()
    with (ROOT/"external_inputs.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    groups=sorted({r["group"] for r in rows})
    if args.list or not args.group:
        for group in groups:
            selection=[r for r in rows if r["group"]==group]
            print(f"{group:16s} {len(selection):3d} files   {selection[0]['license']}")
        return
    if args.group not in groups:parser.error("Unknown group. Choose from "+", ".join(groups))
    versions={}
    for row in rows:
        if row["group"]!=args.group:continue
        if args.check:
            path=ROOT/row["path"]
            if not path.is_file() or sha(path)!=row["sha256"]:
                raise SystemExit(f"Missing or changed {row['path']}. Run python fetch_data.py {args.group}")
        else:
            acquire(row,versions)
    print(f"SHA-256 verified for {args.group}")
if __name__=="__main__":
    main()
