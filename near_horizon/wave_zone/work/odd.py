"""Check extra neutral multipoles visible to the chiral parent's flux."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from neutral import run,np

if __name__=="__main__":
    for value in sys.argv[1:]:
        e=float(value)
        run(e,16,36,"pole",24.,1+np.sqrt(e),128.,7,64.,
                          "odd_%.8f.csv"%e,degrees=(3,5))
