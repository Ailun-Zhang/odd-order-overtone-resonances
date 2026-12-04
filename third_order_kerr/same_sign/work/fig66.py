'Fig66.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import run66

if __name__ == "__main__":
    a = sys.argv
    run66.run(float(a[1]), float(a[2]), int(a[3]), int(a[4]), a[5], a[6] if len(a) > 6 and a[6] != "-" else None)
