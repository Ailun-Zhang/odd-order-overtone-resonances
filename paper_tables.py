"""Display a stored calculation behind a numbered supplemental table."""
import argparse
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def main():
    records=json.loads((ROOT/"paper_records.json").read_text(encoding="utf8"))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table",choices=records)
    name=parser.parse_args().table
    path=ROOT/records[name]
    if name in {"S6","S7","S9","S10"}:
        with (ROOT/"third_order_kerr/manuscript_spins.txt").open(encoding="utf8") as nodes:
            spins={float(r["chi"]) for r in csv.DictReader(nodes,delimiter="\t") if r["table"]==name}
        with path.open(encoding="utf8",newline="") as f:
            rows=csv.DictReader(f)
            print(", ".join(rows.fieldnames))
            for row in rows:
                if name in ("S6","S9") and float(row["chi"]) not in spins:continue
                if name=="S7" and float(row["chi"])!=.692085:continue
                if name=="S9" and row["channel"] not in ("Z66_000","Z76_000"):continue
                if name=="S10" and row["channel"] not in ("R44_00","R44_01","R44_11"):continue
                print(", ".join(row.values()))
    else:
        print(path.read_text(encoding="utf8").rstrip())
if __name__=="__main__":
    main()
