"""Schwarzschild-connected 22 frequencies and conventions shared by the analyses."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CONTINUED_FRACTIONS_DIR = (_RELEASE_ROOT / 'spectrum/continued_fractions')
LADDER_DIR = (_RELEASE_ROOT / 'spectrum/ladder')
KY = 0.692085
CHANNELS = {q: (int(q[0]), int(q[1]), int(q[3]))
            for q in ("00c0", "00c1", "01c0", "01c1", "11c0", "11c1")}
sys.dont_write_bytecode = True  # The original solver directories are read-only inputs.
sys.path.insert(0, str(CONTINUED_FRACTIONS_DIR / "work" / "solver"))
from leaver import solve


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (DATA / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def pair(row, key):
    return complex(float(row[key + "_re"]), float(row[key + "_im"]))


def fields(key, value):
    return {key + "_re": value.real, key + "_im": value.imag}


def omega_drive(modes, channel):
    a, b, c = CHANNELS[channel]
    return modes[..., a] + modes[..., b] - modes[..., c].conj()


class Spectrum:
    def __init__(self):
        rows = csv_rows(DATA / "qnm_22_tracks.csv")
        self.grid = np.array([float(r["chi"]) for r in rows if int(r["n"]) == 0])
        self.w = np.array([pair(r, "omega") for r in rows]).reshape(len(self.grid), 6)
        self.interpolate = CubicSpline(self.grid, self.w, extrapolate=False)

    def at(self, chi):
        value = self.interpolate(chi)
        if not np.all(np.isfinite(value)):
            raise ValueError(f"Spin outside tracks: {chi}")
        return value


def generate():
    # ladder supplies the Schwarzschild seeds. n=5 is an adjacent-pole control.
    known = [r for r in csv_rows(LADDER_DIR / "data" / "selection_poles.csv")
             if (r["ell"], r["m"]) == ("2", "2")]
    seeds = sorted((int(r["n"]), complex(float(r["re"]), float(r["im"])))
                   for r in known if float(r["chi"]) == 0 and int(r["n"]) <= 5)
    modes = np.array([w for _, w in seeds])
    assert len(modes) == 6
    grid = np.unique(np.r_[np.arange(96) / 100, .692, KY])
    rows = []
    for chi in grid:
        previous = modes.copy()
        for n, seed in enumerate(previous):
            w, A = solve(2, 2, n, chi, seed, N=1800)
            modes[n], _ = solve(2, 2, n, chi, w, A, N=3600)
            step = abs(modes[n] - seed)
            assert step < 0.06 and abs(w - modes[n]) < 2e-9, (chi, n, w, modes[n])
            rows.append(dict(chi=chi, n=n, **fields("omega", modes[n]),
                             delta_depth_abs=abs(w-modes[n]), step_abs=step))
        assert np.all(np.diff(modes.imag) < 0), (chi, modes)
    # Compare every overlapping continued_fractions n<=3 archived point and ladder n<=5 point.
    exact = {(r["chi"], r["n"]): complex(r["omega_re"], r["omega_im"]) for r in rows}
    comps2, comps3 = [], []
    for r in known:
        key = (float(r["chi"]), int(r["n"]))
        if key in exact:
            comps3.append(abs(exact[key] - complex(float(r["re"]), float(r["im"]))))
    for n in range(4):
        for r in csv_rows(CONTINUED_FRACTIONS_DIR / "data" / f"qnm_22{n}.csv"):
            key = (float(r["chi"]), n)
            if key in exact:
                comps2.append(abs(exact[key] - complex(float(r["Re"]), float(r["Im"]))))
    assert max(comps2 + comps3) < 1e-9
    write_csv("qnm_22_tracks.csv", rows)
    print("Depth-doubling maximum", max(r["delta_depth_abs"] for r in rows))
    print("Overlapping two frequency grids and maximum deviations", len(comps2), max(comps2),
          len(comps3), max(comps3))
    w = Spectrum().at(KY)
    print("KY 00c0 detuning", omega_drive(w, "00c0") - w[1])


if __name__ == "__main__":
    generate()
