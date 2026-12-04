
import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from pathlib import Path
import re,hashlib
root=Path(__file__).resolve().parent
s=(_RELEASE_ROOT / 'external_data/quadratic'/'SourceEEE.wl').read_text()
# The first term is the operator contribution -V * Delta(r) * psi1 * psi2.
k=re.search(r'\(1 - \(2\*M\)/r\)\*r\^2\*\(',s).end()-1
depth=0
for j in range(k,len(s)):
    depth+=(s[j]=='(')-(s[j]==')')
    if depth==0:
        break
else:
    raise ValueError("unmatched parenthesis in upstream source")
if not s[j+1:].lstrip().startswith(r'*\[Psi]1l1e[r]*'):
    raise ValueError("counterterm did not multiply the first parent")
(root/'delta_even.wl').write_text("deltaEven = r^2*"+s[k:j+1])
