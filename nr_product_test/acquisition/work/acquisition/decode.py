"""Decode spherical ringdown strain and retain native samples and each |h22| peak.

Run with host Python after fetch.py and fetch_cce.py. Local wheels are added here
so this script does not depend on the user's installed version of sxs/numba.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "waveforms"

sys.dont_write_bytecode = True
os.environ.setdefault("NUMBA_CACHE_DIR", str(RAW / "numba-cache"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import h5py
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from sxs.waveforms.format_handlers import rotating_paired_diff_multishuffle_bzip2 as rpd
from sxs.waveforms.format_handlers import rotating_paired_xor_multishuffle_bzip2 as rpx


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_variant(tag, t, modes, mf, chi, source, group, frame):
    h22 = modes[2]
    candidate = int(np.argmax(abs(h22)))
    assert 4 < candidate < len(t) - 5
    window = slice(candidate - 4, candidate + 5)
    h_spline = CubicSpline(t[window], h22[window])
    tref = t[candidate]
    peak_offset = minimize_scalar(lambda x: -abs(h_spline(tref + x))**2,
                                  bounds=(t[candidate-1]-tref, t[candidate+1]-tref),
                                  method="bounded", options={"xatol": 1e-10})
    tp = tref + peak_offset.x
    post = (t >= tp - 35) & (t <= tp + 240)
    dest = OUT / f"0305_{tag}.npz"
    file_modes = {f"h{ell}2": mode[post] / mf for ell, mode in modes.items()}
    np.savez_compressed(dest, t=t[post] - tp, t_peak=tp, mf=mf, chi=chi, **file_modes)
    w = np.load(dest)
    instfreq = -np.gradient(np.unwrap(np.angle(w['h22'])), w['t'])
    assert (np.diff(w['t']) > 0).all() and 0.43 < np.median(instfreq[(w['t']>15)&(w['t']<30)]) < 0.60
    row = dict(variant=tag, path=dest.relative_to(ROOT).as_posix(), sha256=digest(dest),
               source=source.relative_to(ROOT).as_posix(), source_sha256=digest(source),
               group=group or "/", frame=frame, mf=mf, chi=chi, t_peak=tp,
               native_peak_sample_offset=tref-tp, h_peak_re=h_spline(tp).real/mf,
               h_peak_im=h_spline(tp).imag/mf, t_min=w["t"][0],t_max=w["t"][-1], n=len(w["t"]),
               median_dt_0_60=np.median(np.diff(w["t"])[(w["t"][:-1]>0)&(w["t"][:-1]<60)]),
               tail_100_abs=abs(np.interp(100,w['t'],w['h22'])),tail_150_abs=abs(np.interp(150,w['t'],w['h22'])))
    print(tag, f"peak={tp} mf={mf} chi={chi} max={w['t'][-1]} h_peak={h_spline(tp)/mf} abs100={row['tail_100_abs']}",flush=True)
    return row


def variant(lev, ex):
    mdfile = RAW / ("0305v2/Lev%d" % lev if ex.startswith("R") else "0305v3/Lev%d" % lev) / "metadata.json"
    md = json.loads(mdfile.read_bytes())
    # Both resolutions of this CCE archive include Lev6 reference masses.
    # The separately measured late Bondi masses confirm the common unit.
    scale = (json.loads((RAW / "0305cce" / "GW150914" / "Lev6" / "metadata.json").read_bytes())
             if ex.startswith("R") else md)
    mf = md["remnant_mass"] / (scale["reference_mass1"] + scale["reference_mass2"])
    chi = np.linalg.norm(md["remnant_dimensionless_spin"])
    if ex.startswith("R"):
        name = f"rhOverM_BondiCce_{ex}"
        file = RAW / "0305cce" / "GW150914" / f"Lev{lev}" / "bondi_cce" / f"{name}.h5"
        decoder, group = rpx, None
        frame = "CCE native inertial Bondi frame"
    else:
        file = RAW / "0305v3" / f"Lev{lev}" / ("Strain_N2.h5" if ex=="N2" else "ExtraWaveforms.h5")
        decoder, group = rpd, None if ex=="N2" else f"/Strain_{ex}.dir"
        frame = "SXS v3 inertial CoM-corrected with displacement memory"
    w = decoder.load(file, group=group, transform_to_inertial=False, metadata=md, ignore_validation=False, drop_times_before="begin")
    # The summed ell=2 power locates the merger identically in rotating and inertial frames.
    p = (np.abs(w.ndarray[:,w.index(2,-2):w.index(2,2)+1])**2).sum(axis=1)
    middle = np.searchsorted(w.t, w.t[0] + .50 * (w.t[-1]-w.t[0]))
    tguess = w.t[middle + np.argmax(p[middle:])]
    start, end = np.searchsorted(w.t, [tguess-45, tguess+242])
    chunk = w[start:end]
    if chunk.frame.shape[0] != chunk.n_times:
        chunk._metadata["frame"] = w.frame[start:end]
    inertial = chunk.to_inertial_frame()
    t = np.asarray(inertial.t)
    modes = {l:inertial.ndarray[:,inertial.index(l,2)] for l in (2,3,4)}
    return save_variant(f"Lev{lev}_{ex}", t,modes,mf,chi,file,group,frame)


def horizon(lev):
    directory = RAW / "0305v3" / f"Lev{lev}"
    metadata = json.loads((directory / "metadata.json").read_bytes())
    mref = metadata["reference_mass1"] + metadata["reference_mass2"]
    with h5py.File(directory / "Horizons.h5") as f:
        g = f["AhC.dir"]
        tm, ma = np.asarray(g["ChristodoulouMass.dat"]).T
        ts, x, y, z = np.asarray(g["chiInertial.dat"]).T
        assert np.array_equal(tm, ts)
    return np.column_stack([np.full_like(tm, lev),tm, (tm-tm[0])/mref,
                            ma/mref, x, y, z, np.sqrt(x*x+y*y+z*z)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hor = np.vstack([horizon(lev) for lev in [5,6]])
    np.savetxt(OUT/"0305_horizons.csv", hor, delimiter=",",fmt=["%d"]+["%.16g"]*7,comments="",
               header="lev,t_coord_code,t_since_first_AhC_initial,M_christodoulou_initial,chi_x,chi_y,chi_z,chi")
    rows=[]
    for lev, ex in [(6,"R0267"),(6,"N2"),(5,"R0267"),(6,"R0433"),(5,"R0433"),
                    (5,"N2"),(6,"N3"),(5,"N3"),(6,"N4"),(5,"N4")]:
        rows.append(variant(lev, ex))
        with (OUT / "0305_variants.csv").open("w", newline="",encoding="utf-8") as out:
            wr = csv.DictWriter(out,fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)


if __name__ == "__main__":
    main()


