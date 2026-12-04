"""Readable acquisition hints for standalone research programs."""
import sys
from pathlib import Path
import csv

def explain_missing_inputs():
    if getattr(sys.excepthook, "_release_hook", False):
        return
    previous = sys.excepthook
    def explain(kind, error, traceback):
        if isinstance(error, FileNotFoundError):
            print(f"Missing input {error.filename or error}.", file=sys.stderr)
            root=Path(__file__).resolve().parent
            if error.filename:
                path=Path(error.filename).resolve()
                if path.is_relative_to(root) and (root/"intermediates.txt").is_file():
                    name=path.relative_to(root).as_posix()
                    with (root/"intermediates.txt").open(encoding="utf8") as stream:
                        if any(r["path"]==name for r in csv.DictReader(stream,delimiter="\t")):
                            print(f"From the release root run python -B intermediates.py {name.split('/')[0]}",file=sys.stderr)
                            return
            print("From the release root run python fetch_data.py --list for external inputs. "
                  "For derived fields and remnant-frame strains, follow REPRODUCING.md.", file=sys.stderr)
        elif isinstance(error, ModuleNotFoundError):
            print(f"Missing package or solver module {error.name}. See the requirements and optional stages in REPRODUCING.md.", file=sys.stderr)
        else:
            previous(kind,error,traceback)
    explain._release_hook = True
    sys.excepthook = explain
