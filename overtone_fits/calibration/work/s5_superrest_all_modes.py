'S5a: remnant superrest CCE strain of SXS:BBH:0305 with ALL modes (l <= 8, every m), for the m = 0 test.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import gc
import json
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent
FRAME_TOOLS = (_RELEASE_ROOT / 'nr_product_test/acquisition') / "work" / "acquisition"
sys.path.insert(0, str(FRAME_TOOLS))
sys.dont_write_bytecode = True
import decode  # noqa: E402  (adds acquisition data/raw/pydeps to sys.path; defines RAW, OUT)
import angular_quadrature as quadrature  # noqa: E402
sys.modules["spinsfast"] = quadrature
import numpy as np  # noqa: E402
import scri  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402
import superrest as frame_tools  # noqa: E402  (only read_modes and FIELDS are used)

lev = int(sys.argv[1]) if len(sys.argv) > 1 else 6
radius = sys.argv[2] if len(sys.argv) > 2 else "R0267"
anchor, padding, charge_ell, grid_size = 200, 45, 8, 49
OUTDIR = WORK / "data"
OUTDIR.mkdir(exist_ok=True)

with threadpool_limits(limits=1):
    key = f"Lev{lev}_{radius}"
    native = np.load(decode.OUT / f"0305_{key}.npz")
    tp = float(native["t_peak"])
    mf, chi = float(native["mf"]), float(native["chi"])
    md = json.loads((decode.RAW / "0305v2" / f"Lev{lev}" / "metadata.json").read_bytes())
    directory = decode.RAW / "0305cce" / "GW150914" / f"Lev{lev}" / "bondi_cce"
    late = np.arange(anchor - padding, anchor + padding + 0.01, 2.)
    abd = scri.AsymptoticBondiData(time=late, ell_max=charge_ell, multiplication_truncator=max)
    for name, (_, factor) in frame_tools.FIELDS.items():
        t, a, file = frame_tools.read_modes(directory, name, md, tp, lev, radius)
        at_late = CubicSpline(t - tp, a[:, :(charge_ell + 1) ** 2], axis=0)(late)
        if name == "h":
            full_t, full_h = t - tp, a
            abd.sigma[:] = factor * at_late
            abd.sigma = abd.sigma.bar
        else:
            getattr(abd, name)[:] = factor * at_late
        gc.collect()
    print(key, "charge solver start", flush=True)
    transformed, bms, errors = abd.map_to_superrest_frame(
        t_0=anchor, padding_time=padding - 10, ell_max=charge_ell, alpha_ell_max=charge_ell,
        N_itr_maxes={"superrest": 2, "CoM_transformation": 4, "rotation": 4, "supertranslation": 4},
        rel_err_tols={"CoM_transformation": 1e-8, "rotation": 1e-8, "supertranslation": 1e-8})
    print(key, "charge residuals", errors, "boost", bms.boost_velocity, flush=True)
    times = np.arange(-52., 277.0001, .1)
    strain = scri.WaveformModes(t=times, data=CubicSpline(full_t, full_h, axis=0)(times)[:, 4:],
                                ell_min=2, ell_max=8, dataType=scri.h, frameType=scri.Inertial,
                                m_is_scaled_out=True, r_is_scaled_out=True)
    params = dict(supertranslation=bms.supertranslation, frame_rotation=bms.frame_rotation.components,
                  boost_velocity=bms.boost_velocity, n_theta=grid_size, n_phi=grid_size)
    grid = strain.to_grid(**params)
    modes = quadrature.map2salm(grid.data.reshape(-1, grid.n_theta, grid.n_phi), -2, 8)
    tg = np.asarray(grid.t)
    h22 = modes[:, 8]
    j = int(np.argmax(abs(h22)))
    win = slice(j - 4, j + 5)
    spl = CubicSpline(tg[win], h22[win])
    off = minimize_scalar(lambda x: -abs(spl(tg[j] + x)) ** 2, bounds=(tg[j - 1] - tg[j], tg[j + 1] - tg[j]),
                          method="bounded", options={"xatol": 1e-10}).x
    tpk = tg[j] + off
    keep = (tg >= tpk - 35) & (tg <= tpk + 240)
    rec = dict(variant=key + "_SR", anchor_M=anchor, padding_M=padding, ell_charge=charge_ell, grid=grid_size,
               boost_velocity=np.asarray(bms.boost_velocity).tolist(),
               supertranslation_re=np.asarray(bms.supertranslation).real.tolist(),
               supertranslation_im=np.asarray(bms.supertranslation).imag.tolist(),
               charge_solver_errors=np.array(errors).tolist(), peak_time_in_native_frame_M=float(tpk),
               mf=mf, chi=chi)
    np.savez_compressed(OUTDIR / f"0305_{key}_SR_allmodes.npz", t=tg[keep] - tpk, modes=modes[keep] / mf, mf=mf,
                        chi=chi, t_peak_native=tpk)
    (OUTDIR / f"0305_{key}_SR_allmodes_bms.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    # consistency with acquisition's saved superrest h22 (same frame construction)
    r6 = np.load(decode.OUT / f"0305_{key}_SR.npz")
    a = CubicSpline(tg[keep] - tpk, modes[keep, 8] / mf)(r6["t"][(r6["t"] > -30) & (r6["t"] < 200)])
    b = r6["h22"][(r6["t"] > -30) & (r6["t"] < 200)]
    print(key, "max |h22 - acquisition SR h22| / max|h22| =", float(np.max(abs(a - b)) / np.max(abs(b))), flush=True)
    print(key, "saved", OUTDIR / f"0305_{key}_SR_allmodes.npz", flush=True)
