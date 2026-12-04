"""Run the manufactured (4,4) forcing controls at the archived cuts and orders."""
import csv
from pathlib import Path
from threadpoolctl import threadpool_limits
from causal_cascade_run import verify_control
from quadratic_td_shoot import write_csv

STUDY=Path(__file__).resolve().parents[1]
if __name__=="__main__":
    with (STUDY/"control_settings.txt").open(newline="",encoding="utf8") as f:
        cases=list(csv.DictReader(f,delimiter="\t"))
    with threadpool_limits(1):
        rows=[verify_control(int(r["N"]),float(r["dt"]),float(r["cut"]),int(r["degree"])) for r in cases]
    write_csv(STUDY/"data/causal_cascade_440_checks.csv", rows)
