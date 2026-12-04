'dilation break test: the rescaling projection of rescale_projection.py with a different parent helicity content.\nBETA (projection/matching: coefficient of the reflected helicity in the parent metric, physical value 0.4779 i) is overridden in the\nimported gauge_interface module: 0 -> single Hertz helicity A only; 1 -> equal weight of both structures.'
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import sys
import numpy as np
import rescale_projection as RP
import gauge_interface as GI

beta = complex(float(sys.argv[1]), float(sys.argv[2]))
eps_list = [float(v) for v in sys.argv[3:]] or [6.25e-4, 1.5625e-4, 3.90625e-5]
print("physical BETA", GI.BETA, "-> override", beta)
GI.BETA = beta
with np.load(RP.R47 / "gravity_primary_metrics.npz") as f:
    cal, _, _ = RP.calibrate(dict(f), 17, 44, 6)
orig = RP.hertz.radial
RP.hertz.radial = RP.radial
rows = []
try:
    for e in eps_list:
        obj = RP.Rescale(e, cal, "const")
        vol, rem, dflux, f0, f1, nseg = RP.integrate(obj, 4.0, 1.0)
        rows.append((e, vol))
        print("eps %.6g  I = %.10f%+.10fi  identity error %.1e" % (e, vol.real, vol.imag, abs(vol - rem - dflux)), flush=True)
        obj.shell.modes.cache_clear()
finally:
    RP.hertz.radial = orig
for (e1, v1), (e2, v2) in zip(rows[:-1], rows[1:]):
    print("  eps %.6g -> %.6g : |dI|/(d eps) = %.5f" % (e1, e2, abs(v1 - v2) / (e1 - e2)))
