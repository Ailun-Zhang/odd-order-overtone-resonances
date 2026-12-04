"""Measure the constant rotation from KY Fig. 9 to a peak-aligned 0305 waveform."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path

import fitz
import numpy as np
from scipy.interpolate import CubicSpline


ROOT = Path(__file__).resolve().parents[2]
SOURCE = (_RELEASE_ROOT / 'pair_and_models/pair/work/digitize/ky_v1.pdf')
NR = (_RELEASE_ROOT / 'spectrum/ladder/data/response_nr22.csv')


def ky_trace():
    """Digitize both dashed black NR curves with the 0 and +0.2 tick strokes."""
    with fitz.open(SOURCE) as pdf:
        paths = {p["seqno"]: p for p in pdf[8].get_drawings()}
    def panel(index, tick_zero, tick_pos):
        path = paths[index]
        assert path["dashes"] != "[] 0" and len(path["items"]) == 120
        points = [s[1] for s in path["items"]] + [path["items"][-1][2]]
        x = np.array([v.x for v in points])
        y = np.array([v.y for v in points])
        y0, ypos = paths[tick_zero]["rect"].y0, paths[tick_pos]["rect"].y0
        return 3 + 12 * (x-x[0])/(x[-1]-x[0]), 0.2*(y0-y)/(y0-ypos)
    t, hr = panel(39, 23, 27)
    ti, hi = panel(90, 74, 78)
    np.testing.assert_array_equal(t, ti)
    return t, hr + 1j*hi


def rotation_from_ky(t, h):
    """One orientation for the run, determined independently of secular fitting."""
    tfig, hfig = ky_trace()
    interpolated = CubicSpline(t, h, extrapolate=False)(tfig)
    if not np.isfinite(interpolated).all():
        raise ValueError("NR interpolation does not cover KY points at 3 through 15 M_initial")
    rows = []
    for first, last in [(3, 15), (3, 7), (7, 11), (11, 15)]:
        keep = (tfig >= first) & (tfig <= last)
        reference, target = hfig[keep], interpolated[keep]
        phase = np.angle(np.vdot(reference, target))
        residual = np.linalg.norm(np.exp(1j*phase)*reference-target)/np.linalg.norm(target)
        scale = abs(np.vdot(reference,target)/np.vdot(reference,reference))
        rows.append(dict(t_min_Minitial=first,t_max_Minitial=last,
                         n=int(keep.sum()),phase_KY_to_NR_rad=phase,
                         rotation_re=np.cos(phase),rotation_im=np.sin(phase),
                         optimum_amp_ratio_NR_over_KY=scale,
                         relative_residual_phase_only=residual))
    return rows


if __name__ == "__main__":
    t, hr, hi = np.loadtxt(NR, delimiter=",", skiprows=1).T
    rows = rotation_from_ky(t, hr+1j*hi)
    with (ROOT/"data/physics_ky_frame_0305.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
    print(rows[0])
