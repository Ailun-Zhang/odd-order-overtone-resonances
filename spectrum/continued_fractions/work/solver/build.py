"""Build binary64/long-double/binary128 C kernels with GCC (MinGW on Windows)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

root=Path(__file__).resolve().parent
cc=shutil.which("gcc")
if not cc:
    raise SystemExit("GCC with libquadmath is required to build the reference kernels.")
env=os.environ.copy()
env["PATH"]=str(Path(cc).parent)+os.pathsep+env.get("PATH","")
suffix=".dll" if sys.platform=="win32" else ".so"
for name,define in [("fractions",[]),("fractions_wide",["-DWIDE"]),("fractions_quad",["-DQUAD"])]:
    flags=["-std=gnu99","-O3","-shared"]
    if sys.platform=="win32":
        flags+=["-static"]
    else:
        flags+=["-fPIC"]
    args=[cc,*flags,*define,str(root/"fractions.c"),"-o",str(root/(name+suffix))]
    if define==["-DQUAD"]:
        args+=["-lquadmath"]
    if sys.platform!="win32":
        args+=["-lm"]
    subprocess.run(args,check=True,env=env)
