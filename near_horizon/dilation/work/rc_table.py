"dilation S1+S2: finite-spin drive table with explicit normalization bridge to flux's K_tau."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import sys
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PF = HERE.parents[1]
sys.path.insert(0, str((_RELEASE_ROOT / 'third_order_kerr/mixed') / "work"))
import modes as M  # noqa: E402

GUESS = {0: 0.37367168441804 - 0.08896231568894j, 1: 0.34671099687916 - 0.27391487529123j}
H_SMOOTH = 0.100857200326          # Letter/SM: Delta_pole = H eps^3 for (2,2)
DELTA = 2.050928966178

# full coupling Z00c0 (EEE) and single-helicity channel UUU, mean lip, KY normalization (helicity at chi = 0, mixed elsewhere)
Z = {
    0.0:      dict(EEE=0.1349724464 + 0.0172575460j, UUU=-0.0045976282 + 0.0046899957j, err=1e-8),
    0.3:      dict(EEE=0.2084185 + 0.0277772j,       UUU=-0.0061234 + 0.0119133j,       err=3e-4),
    0.5:      dict(EEE=0.2835100 + 0.0468939j,       UUU=-0.0088209 + 0.0236105j,       err=3e-4),
    0.692085: dict(EEE=0.3983270 + 0.0899917j,       UUU=-0.0154847 + 0.0493415j,       err=1e-4),
}
EXTRA = HERE / "z_extra.json"      # later spins: {"0.8": {"EEE": [re, im], "UUU": [re, im], "err": 1e-3}, ...}
if EXTRA.exists():
    for k, v in json.load(open(EXTRA)).items():
        Z[float(k)] = dict(EEE=complex(*v["EEE"]), UUU=complex(*v["UUU"]), err=v.get("err", float("nan")))

CACHE = HERE / "qnm_cache.json"


def qnm_pair(chi):
    cache = json.load(open(CACHE)) if CACHE.exists() else {}
    key = "%.6f" % chi
    if key not in cache:
        out = {}
        for n in (0, 1):
            w = GUESS[n]
            step = 0.005 if chi <= 0.95 else 0.001
            grid = np.linspace(0, chi, int(np.ceil(chi / step)) + 1) if chi > 0 else [0.0]
            for c in grid:
                w, A, ls, b = M.qnm(float(c), 2, 2, n, -2, w)
            out[str(n)] = [w.real, w.imag, float(np.real(b[0])), float(np.imag(b[0]))]
        cache[key] = out
        json.dump(cache, open(CACHE, "w"), indent=1)
    c0, c1 = cache[key]["0"], cache[key]["1"]
    return complex(c0[0], c0[1]), complex(c1[0], c1[1]), complex(c0[2], c0[3]), complex(c1[2], c1[3])


def fmt(z, nd=6):
    return "%+.*f%+.*fi" % (nd, z.real, nd, z.imag)


def main():
    chis = [float(x) for x in sys.argv[1:]] or [0.0, 0.3, 0.5, 0.692085, 0.8, 0.9, 0.95, 0.99]
    lines = []
    lines.append("chi eps kappa | Delta | d=|Delta|/g1 | d/(0.1344763 eps^2) | Delta/(H eps^3) | g0/kappa g1/kappa | b2(0) b2(1) | F")
    rows = []
    for chi in chis:
        w0, w1, b0, b1 = qnm_pair(chi)
        eps = np.sqrt(1 - chi * chi)
        kap = eps / (2 * (1 + eps))
        Dl = 2 * w0 - np.conj(w0) - w1
        d = abs(Dl) / (-w1.imag)
        F = b0 * abs(b0) ** 2 / b1
        rows.append((chi, eps, kap, w0, w1, Dl, d, b0, b1, F))
        lines.append("%.6f %.6f %.6f | %s | %.5f | %.4f | %s | %.4f %.4f | %s %s | %s" % (
            chi, eps, kap, fmt(Dl, 7), d, d / (0.1344762671 * eps ** 2), fmt(Dl / (H_SMOOTH * eps ** 3), 4),
            -w0.imag / kap, -w1.imag / kap, fmt(b0, 5), fmt(b1, 5), fmt(F, 5)))
    lines.append("")
    lines.append("chi eps | channel | z | DRIVE=-i Delta z | EPSK=2(1+eps)DRIVE | K_tau(pair, sph)=EPSK/eps | K_tau(flux norm)=F*EPSK/eps | |.| arg(deg)")
    for (chi, eps, kap, w0, w1, Dl, d, b0, b1, F) in rows:
        if round(chi, 6) not in Z:
            continue
        for ch in ("EEE", "UUU"):
            z = Z[round(chi, 6)][ch]
            drive = -1j * Dl * z
            epsk = 2 * (1 + eps) * drive
            kt = epsk / eps
            ktF = F * kt
            lines.append("%.6f %.6f | %s | %s | %s | %s | %s | %s | %.6f %.2f" % (
                chi, eps, ch, fmt(z, 7), fmt(drive, 7), fmt(epsk, 7), fmt(kt, 6), fmt(ktF, 6), abs(ktF),
                np.degrees(np.angle(ktF))))
    txt = "\n".join(lines)
    print(txt)
    (HERE / "rc_table.out").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
