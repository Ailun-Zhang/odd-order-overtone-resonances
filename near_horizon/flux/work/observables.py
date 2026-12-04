"""Assemble the figure table and signed Kerr-equivalent charge variations.

Run after spectrum.py, fluxes.py, the daughter-transfer and frozen-response
calculations. Each waveform coefficient uses a single unit-norm strain mode.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
from pathlib import Path

import mpmath as mp
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def table(name):
    with (DATA/name).open(newline="", encoding="utf-8-sig") as stream:
        return {float(row["epsilon"]): {k: float(v) for k, v in row.items()}
                for row in csv.DictReader(stream)}


def write(name, rows):
    with (DATA/name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def check_charge(e, x, y, de, dk, do):
    """Independent derivatives of the original Kerr functions at fixed M_f=1."""
    with mp.workdps(65):
        ep, mx, jy = map(mp.mpf, map(str, (e, x, y)))
        chi = mp.sqrt(1-ep**2)

        def kerr(p):
            mass = 1+p*mx
            spin = (chi+p*jy)/mass**2
            gap = mp.sqrt(1-spin**2)
            return (gap, gap/(2*mass*(1+gap)), spin/(2*mass*(1+gap)))

        actual = [mp.diff(lambda p: kerr(p)[i], 0) for i in range(3)]
        actual[1] /= kerr(0)[1]
        actual[2] /= kerr(0)[2]
        assert np.allclose(list(map(float, actual)), [de, dk, do],
                           rtol=1e-9, atol=1e-10)


def main():
    spectra, fluxes = table("spectrum.csv"), table("fluxes.csv")
    frozen, conversion = table("frozen_response.csv"), table("reflection_transfer.csv")
    assert spectra.keys() == fluxes.keys() == frozen.keys() == conversion.keys()
    assert len(spectra) == 15 and min(spectra) == .0001 and max(spectra) == .3
    charge_rows, figure_rows = [], []
    for e, sp in spectra.items():
        fl, model, trans = fluxes[e], frozen[e], conversion[e]
        chi, kappa = sp["chi"], sp["kappa"]
        w0 = complex(sp["w0_re"], sp["w0_im"])
        w1 = complex(sp["w1_re"], sp["w1_im"])
        wprime = complex(sp["dw0_de_re"], sp["dw0_de_im"])
        gamma = -w0.imag
        detuning = complex(sp["detuning_re"], sp["detuning_im"])
        charge = dict(epsilon=e)
        for name, x, y in (
            ("bondi", fl["tail_E_inf"], fl["tail_J_inf"]),
            ("hcut", -fl["tail_M_H_cut"], -fl["tail_J_H"])):
            # Signed current-minus-final coefficient at the native boundary
            # time zero. The cut's area and spin give a stable gap difference.
            de = chi*(2*chi*x-y)/e
            if name == "hcut":
                assert np.isclose(de, -fl["tail_epsilon_H_cut"], rtol=2e-9)
                de = -fl["tail_epsilon_H_cut"]
            dk, do = de/(e*(1+e))-x, -x-de/chi**2
            check_charge(e, x, y, de, dk, do)
            d = wprime*de - w0*x
            sideband = 1j*d/(2*gamma)
            for key, value in (("x", x), ("y", y), ("delta_epsilon", de),
                               ("delta_kappa_over_kappa", dk), ("delta_Omega_over_Omega", do),
                               ("M_delta_omega_re", d.real), ("M_delta_omega_im", d.imag),
                               ("phase_sideband_re", sideband.real),
                               ("phase_sideband_im", sideband.imag)):
                charge[f"{name}_{key}"] = value
        charge_rows.append(charge)

        kt = complex(model["k_frozen_tau_re"], model["k_frozen_tau_im"])
        def threshold(time):
            gain = kappa*abs(np.expm1(-1j*detuning*time)/detuning) if detuning else kappa*time
            return 1/np.sqrt(abs(kt)*gain)

        reflect_scale = trans["theta_H0_cubed_over_H1"]*sp["matched_b0_first_abs"]
        figure_rows.append(dict(
            epsilon=e, kappaM=kappa, detuning_over_gamma1=sp["detuning_abs_over_gamma1"],
            K_phase_only_tau_abs=0., K_frozen_tau_re=kt.real, K_frozen_tau_im=kt.imag,
            K_frozen_tau_abs=abs(kt), eps2_K_frozen_tau_abs=e**2*abs(kt),
            K_frozen_t_over_M_abs=kappa*abs(kt),
            Aeq_frozen_rho1_one_parent_damping=threshold(1/gamma),
            Aeq_frozen_rho1_one_daughter_damping=threshold(-1/w1.imag),
            A_unit_fractional_hcut_temperature=1/np.sqrt(abs(charge["hcut_delta_kappa_over_kappa"])),
            b0_reflected_frequency_shift_abs=sp["matched_b0_first_abs"],
            reflected_radial_ratio_sminus2_abs=sp["matched_radial_reflection_sminus2_abs"],
            reflected_radial_ratio_splus2_abs=sp["matched_radial_reflection_splus2_abs"],
            Hnorm_parent_cubed_over_daughter=trans["theta_H0_cubed_over_H1"],
            reflection_scale_theta_times_abs_b0=reflect_scale,
            K_GR_neutral_tau_abs=None, R_GR_reflected_tau_abs=None,
            Aeq_GR_rho1_one_parent_damping=None))
    write("charge_response.csv", charge_rows)
    write("figure_data.csv", figure_rows)
    print(f"Checked 3 Kerr derivatives on 2 boundaries at {len(spectra)} spins.")


if __name__ == "__main__":
    main()
