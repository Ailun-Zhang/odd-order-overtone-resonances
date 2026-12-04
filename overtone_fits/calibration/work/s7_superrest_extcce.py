'S7 superrest extcce.'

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
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
os.environ["NUMBA_CACHE_DIR"] = str(WORK / "data" / "numba-cache")
sys.path.insert(0, str((_RELEASE_ROOT / 'nr_product_test/acquisition') / "work" / "acquisition"))
sys.dont_write_bytecode = True
import decode  # noqa: E402  (puts acquisition's local wheels first; provides the sxs decoders rpd/rpx)
import angular_quadrature as quadrature  # noqa: E402
sys.modules["spinsfast"] = quadrature
import numpy as np  # noqa: E402
import scri  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

sim, lev, radius = sys.argv[1:4]
anchor = int(sys.argv[4]) if len(sys.argv) > 4 else 200
padding, charge_ell, grid_size = 45, 8, 49
DATA = (_RELEASE_ROOT / 'external_data') / "extcce" / sim / lev
md = json.loads((DATA / "metadata.json").read_bytes())
mf = md["remnant_mass"] / (md["reference_mass1"] + md["reference_mass2"])
chi = float(np.linalg.norm(md["remnant_dimensionless_spin"]))
FIELDS = {"h": ("rhOverM", 0.5), "psi0": ("r5Psi0OverM3", 2.), "psi1": ("r4Psi1OverM2", -np.sqrt(2)),
          "psi2": ("r3Psi2OverM", 1.), "psi3": ("r2Psi3", -1 / np.sqrt(2)), "psi4": ("rMPsi4", .5)}
t_start = time.time()


def load(stem):
    f = DATA / f"{stem}_BondiCce_{radius}.h5"
    form = json.loads(f.with_suffix(".json").read_bytes()).get("sxs_format", "")
    dec = decode.rpd if "diff" in form else decode.rpx
    return dec.load(f, transform_to_inertial=False, metadata=md, ignore_validation=False, drop_times_before="begin")


def inertial_slice(w, lo_t, hi_t, step=1):
    lo, hi = np.searchsorted(w.t, [lo_t, hi_t])
    z = w[lo:hi:step]
    if z.frame.shape[0] != z.n_times:
        z._metadata["frame"] = w.frame[lo:hi:step]
    it = z.to_inertial_frame()
    a = it.ndarray.copy()
    if it.ell_min > 0:                       # Ext-CCE files start at l = 2: pad to the l_min = 0 layout of acquisition's files
        a = np.concatenate([np.zeros((a.shape[0], it.ell_min ** 2), dtype=a.dtype), a], axis=1)
    return np.asarray(it.t).copy(), a


with threadpool_limits(limits=1):
    wh = load("rhOverM")
    p2 = (np.abs(wh.ndarray[:, wh.index(2, -2):wh.index(2, 2) + 1]) ** 2).sum(axis=1)   # rotation invariant
    half = np.searchsorted(wh.t, wh.t[0] + 0.5 * (wh.t[-1] - wh.t[0]))
    tguess = wh.t[half + int(np.argmax(p2[half:]))]
    th, ah = inertial_slice(wh, tguess - 70, tguess + 300)
    j = int(np.argmax(abs(ah[:, 8])))                       # index l(l+1)+m with ell_min = 0 layout: (2,2) -> 8
    spl = CubicSpline(th[j - 4:j + 5], ah[j - 4:j + 5, 8])
    tp = th[j] + minimize_scalar(lambda x: -abs(spl(th[j] + x)) ** 2, bounds=(th[j - 1] - th[j], th[j + 1] - th[j]),
                                 method="bounded", options={"xatol": 1e-10}).x
    assert th[-1] - tp >= anchor + padding, f"data end {th[-1]-tp:.1f} M after peak < anchor + padding"
    print(f"{sim} {lev} {radius}: native |h22| peak at {tp:.4f}; data to peak + {th[-1]-tp:.1f} M; mf = {mf:.6f}, chi = {chi:.6f} "
          f"[{time.time()-t_start:.0f}s]", flush=True)
    late = np.arange(anchor - padding, anchor + padding + 0.01, 2.)
    abd = scri.AsymptoticBondiData(time=late, ell_max=charge_ell, multiplication_truncator=max)
    ncol = (charge_ell + 1) ** 2
    for name, (stem, factor) in FIELDS.items():
        if name == "h":
            tt, aa = th, ah
        else:
            ww = load(stem)
            tt, aa = inertial_slice(ww, tp + anchor - padding - 10, tp + anchor + padding + 10, step=5)
            del ww
        at_late = CubicSpline(tt - tp, aa[:, :ncol], axis=0)(late)
        if name == "h":
            abd.sigma[:] = factor * at_late
            abd.sigma = abd.sigma.bar
        else:
            getattr(abd, name)[:] = factor * at_late
        gc.collect()
    p_bondi = abd.bondi_four_momentum()
    transformed, bms, errors = abd.map_to_superrest_frame(
        t_0=anchor, padding_time=padding - 10, ell_max=charge_ell, alpha_ell_max=charge_ell,
        N_itr_maxes={"superrest": 2, "CoM_transformation": 4, "rotation": 4, "supertranslation": 4},
        rel_err_tols={"CoM_transformation": 1e-8, "rotation": 1e-8, "supertranslation": 1e-8})
    print(f"   charge residuals {np.array(errors)}, boost {np.asarray(bms.boost_velocity)} [{time.time()-t_start:.0f}s]",
          flush=True)
    times = np.arange(-52., 277.0001, .1)
    strain = scri.WaveformModes(t=times, data=CubicSpline(th - tp, ah, axis=0)(times)[:, 4:], ell_min=2, ell_max=8,
                                dataType=scri.h, frameType=scri.Inertial, m_is_scaled_out=True, r_is_scaled_out=True)
    grid = strain.to_grid(supertranslation=bms.supertranslation, frame_rotation=bms.frame_rotation.components,
                          boost_velocity=bms.boost_velocity, n_theta=grid_size, n_phi=grid_size)
    modes = quadrature.map2salm(grid.data.reshape(-1, grid.n_theta, grid.n_phi), -2, 8)
    tg = np.asarray(grid.t)
    j = int(np.argmax(abs(modes[:, 8])))
    spl = CubicSpline(tg[j - 4:j + 5], modes[j - 4:j + 5, 8])
    tpk = tg[j] + minimize_scalar(lambda x: -abs(spl(tg[j] + x)) ** 2, bounds=(tg[j - 1] - tg[j], tg[j + 1] - tg[j]),
                                  method="bounded", options={"xatol": 1e-10}).x
    keep = (tg >= tpk - 35) & (tg <= tpk + 240)
    lt = (tg - tpk > 150) & (tg - tpk < 230)
    tag = f"s7_{sim}_{lev}_{radius}" + ("" if anchor == 200 else f"_A{anchor}")
    rec = dict(sim=sim, lev=lev, radius=radius, anchor_M=anchor, mf=mf, chi=chi, native_peak=float(tp),
               superrest_peak_minus_native_M=float(tpk), charge_solver_errors=np.array(errors).tolist(),
               boost_velocity=np.asarray(bms.boost_velocity).tolist(),
               late_bondi_momentum=np.mean(p_bondi, axis=0).tolist(),
               late_rms_h22=float(np.sqrt(np.mean(abs(modes[lt, 8] / mf) ** 2))),
               late_mean_h20=float(np.mean(modes[lt, 6].real / mf)), late_mean_h40=float(np.mean(modes[lt, 20].real / mf)))
    np.savez_compressed(WORK / "data" / f"{tag}.npz", t=tg[keep] - tpk, modes=modes[keep] / mf, mf=mf, chi=chi,
                        t_peak_native=tp + tpk)
    (WORK / "data" / f"{tag}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"   superrest peak at native peak {tpk:+.4f} M; late rms |h22| {rec['late_rms_h22']:.2e}; late h20 "
          f"{rec['late_mean_h20']:+.2e}, h40 {rec['late_mean_h40']:+.2e}; wrote {tag}.npz [{time.time()-t_start:.0f}s]",
          flush=True)
