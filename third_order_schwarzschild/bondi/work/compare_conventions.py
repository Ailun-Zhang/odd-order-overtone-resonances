"""Assemble the physical-frequency channel table and neutral-sector diagnostics.

This reads the raw outputs of the Einstein, Bondi, Stokes and Green-overlap
solves. All quantities here are in units of the final Schwarzschild mass.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from math import pi
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
W = 0.37367168441804184 - 0.08896231568893570j
W1 = 0.34671099687916346 - 0.27391487529123480j
DELTA = 2*W - W.conjugate() - W1
PIECES = ("direct", "44", "00", "10", "20", "30", "40")


def rows(f):
    with (DATA / f).open(encoding="utf-8", newline="") as s:
        return list(csv.DictReader(s))


def pair(row, key):
    return complex(float(row[key+"_re"]), float(row[key+"_im"]))


def columns(key, value):
    return {key+"_re": value.real, key+"_im": value.imag}


def save(name, entries):
    with (DATA / name).open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, entries[0])
        out.writeheader()
        out.writerows(entries)


def decomposition():
    ref = [r for r in rows("volume_channel_c63.csv")
           if float(r["scri_cut"]) == .018 and float(r["horizon_cut"]) == .12]
    assert [r["component"] for r in ref] == [*PIECES, "unsplit"]
    entries, assigned, slopes = [], {}, {}
    for r in ref:
        key = r["component"]
        raw = pair(r, "raw_finite_strain")
        shift = pair(r, "finite_bondi_lie")
        contact = pair(r, "finite_bondi_contact")
        z = pair(r, "assigned_strain")
        slope = pair(r, "log_slope")
        assert abs(raw + shift + contact - z) < 5e-14
        assigned[key], slopes[key] = z, slope
        exchange = key not in ("unsplit", "direct")
        ell = int(key[0]) if exchange else None
        entries.append(dict(
            component={"direct":"direct_cubic", "unsplit":"full_separately_solved"}.get(key, "exchange_"+key),
            role="total" if key=="unsplit" else "summand", intermediate_L=ell,
            intermediate_m=int(key[1]) if exchange else None,
            intermediate_parity=("axial" if ell%2 else "polar") if exchange else None,
            **columns("finite_RW_strain", raw), **columns("Bondi_Lie_shift", shift),
            **columns("Bondi_shear_contact", contact), **columns("assigned_strain", z),
            **columns("d_assigned_d_ln_s0", slope)))
    assert abs(sum(assigned[k] for k in PIECES) - assigned["unsplit"]) < 6e-12
    save("contributions.csv", entries)
    return assigned, slopes


def stokes_calibration():
    """One horizon-regular homogeneous solution per neutral radiative sector."""
    alt = rows("quadratic_reference_comparison.csv")
    cuts = rows("resolvent_quadratic_contour_endpoints.csv")
    results = []
    for ell in (2, 3, 4):
        row = rows(f"stokes_half_jump_{ell}_57_22.csv")[0]
        dz = pair(row, "upper_minus_median")
        endpoint = next(r for r in cuts if int(r["ell"])==ell and int(r["m"])==0)
        dh = pair(endpoint, "upper_r_TT_strain_ratio") - pair(endpoint, "median_TT_strain_ratio")
        cat = next(r for r in alt if int(r["l"])==ell and int(r["m"])==0)
        diff = pair(cat, "reference") - pair(cat, "computed")
        results.append(dict(L=ell, **columns("H2_upper_minus_median", dh),
                            **columns("z_upper_minus_median", dz), **columns("dz_dH2", dz/dh),
                            **columns("catalog_minus_median_H2", diff),
                            **columns("catalog_implied_dz", dz*diff/dh)))
    save("stokes_calibration.csv", results)
    dz = sum(pair(r, "z_upper_minus_median") for r in results)
    catalog = sum(pair(r, "catalog_implied_dz") for r in results)
    combined = pair(rows("stokes_half_jump_234_54_24.csv")[0], "upper_minus_median")
    assert abs(dz-combined) < 4e-9
    return dz, catalog


def draw_comparison(v, cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.85), layout="constrained")
    labels = ["Direct", r"$4,4$", r"$0,0$", r"$1,0$", r"$2,0$", r"$3,0$", r"$4,0$"]
    indices = np.arange(len(labels))
    left.barh(indices-.17, [v[k].real for k in PIECES], .32, color="#176d83", label="Real")
    left.barh(indices+.17, [v[k].imag for k in PIECES], .32, color="#bd6226", label="Imaginary")
    left.axvline(0, lw=.8, color=".4")
    left.set(yticks=indices, yticklabels=labels, xlabel="Assigned Bondi strain", ylabel=r"Intermediate $(L,m)$",
             title="Contributions at the physical drive")
    left.invert_yaxis()
    left.legend(loc="lower left", frameon=False)
    left.grid(axis="x", alpha=.18)
    lookup = {r["case"]:pair(r, "z_or_partial") for r in cases}
    choices = [
        ("Khera_Yang_Fig3", "Fig. 3", "D", "#10202e", (-9, -15), "right"),
        ("radial_median", "Full radial", "o", "#176d83", (7, 5), "left"),
        ("omit_00", "Omit (0,0)", "s", "#974a21", (-6, -14), "right"),
        ("omit_10", "Omit (1,0)", "s", "#974a21", (7, 4), "left"),
        ("omit_00_and_10", "Omit both", "s", "#974a21", (7, 4), "left"),
    ]
    for key,label,marker,color,offset,align in choices:
        z = lookup[key]
        right.plot(z.real, z.imag, marker=marker, markersize=7, color=color, linestyle="")
        right.annotate(label, (z.real,z.imag), xytext=offset, textcoords="offset points",
                       ha=align, fontsize=9, color=color)
    right.axhline(0, lw=.7, color=".7")
    right.set(xlim=(.008,.34), ylim=(-.265,.065), aspect="equal",
              xlabel=r"$\mathrm{Re}\,z$", ylabel=r"$\mathrm{Im}\,z$", title="Effect of low-mode deletion")
    right.grid(alpha=.15)
    fig.savefig(DATA / "channel_comparison.png", dpi=185)
    plt.close(fig)


def main():
    v, slopes = decomposition()
    dz, catalog = stokes_calibration()
    ref = rows("comparison.csv")[0]
    baseline, target = pair(ref, "calculation"), pair(ref, "external")
    total = v["unsplit"]
    assert abs(total-baseline) < 5e-8
    case_rows = []

    def case(name, z, meaning, reconstructed=None, parent_part=0j):
        # The right-hand columns contain a physical strain/K only if this row
        # describes, or exactly re-expresses, a real-metric fixed-frame total.
        k = None if reconstructed is None else -1j*DELTA*reconstructed
        case_rows.append(dict(case=name, interpretation=meaning, **columns("z_or_partial", z),
                              **columns("assigned_to_parent", parent_part),
                              fixed_frame_z_re=None if reconstructed is None else reconstructed.real,
                              fixed_frame_z_im=None if reconstructed is None else reconstructed.imag,
                              fixed_frame_K_re=None if k is None else k.real,
                              fixed_frame_K_im=None if k is None else k.imag,
                              abs_difference_from_Fig3_as_listed=abs(z-target)))

    case("radial_median", baseline, "full fixed-frame Bondi strain", baseline)
    case("recomputed_median", total, "new unsplit radial solve", total)
    case("initial_stationary_reference", total, "initial-reference stationary shift consistently restored", total)
    for key in ("00", "10"):
        case("omit_"+key, total-v[key], "nonconserved projected-source finite part at s0=1")
    omit = total-v["00"]-v["10"]
    slope = -slopes["00"]-slopes["10"]
    case("omit_00_and_10", omit, "nonconserved projected-source finite part at s0=1")
    case("omit_00_and_10_s0_2", omit+slope*np.log(2), "nonconserved finite part at s0=2")
    charge = {r["component"]:r for r in rows("bondi_parts_charges.csv") if r["tag"]=="main"}
    # Keeping the parent-only Bondi transformation fixes the charge offset.
    # Subtract the required fraction of each raw metric to zero the *total* charge.
    mass_removed = float(charge["full"]["deltaM_re"])/float(charge["00"]["deltaM_re"])
    spin_removed = float(charge["full"]["deltaJ_re"])/float(charge["10"]["deltaJ_re"])
    mass_suppressed = total-mass_removed*v["00"]
    case("force_zero_decaying_Bondi_mass", mass_suppressed,
         "charge-calibrated nonconserved finite part at s0=1, raw monopole rescaled")
    case("force_zero_decaying_Bondi_mass_and_spin", mass_suppressed-spin_removed*v["10"],
         "charge-calibrated nonconserved finite part at s0=1, both low modes rescaled")
    case("no_finite_strain_corrections", pair(rows("contributions.csv")[-1], "finite_RW_strain"),
         "raw finite part, before finite Bondi conversion")
    for label, shift in (("upper_r_only", dz), ("lower_r_only", -dz)):
        case(label, baseline+shift, "single-sided neutral radiative input, loses real-metric symmetry")
    case("catalog_matched", baseline+catalog, "horizon-regular deformation matching three catalog endpoint strains")
    case("Khera_Yang_Fig3", target, "independent figure value in same stated fixed frame", target)
    gamma = -W.imag
    mass = abs(W)**2/(16*pi*gamma)
    spin = W.real/(8*pi*gamma)
    # Hatsuda & Kimura Eq. (41), chi=a/M=J/M^2 and m=2.
    w_chi = 2*(.0628830795083 + .0009979348536j)
    for label, d in (("Bondi_mass_carrier", -W*mass),
                     ("Bondi_mass_spin_carrier", -W*mass+w_chi*spin)):
        parent_part = 1j*d/(2*gamma)
        case(label, baseline-parent_part, "cubic residual relative to the specified instantaneous carrier",
             baseline, parent_part)
    save("neutral_conventions.csv", case_rows)
    draw_comparison(v, case_rows)
    log_opt = ((target-omit)*slope.conjugate()).real/abs(slope)**2
    print("min distance over real log scales", abs(omit+slope*log_opt-target),
          "at ln s0", log_opt)
    print("raw multipliers to zero Bondi charges", 1-mass_removed, 1-spin_removed)
    print("half jump, catalog shift", dz, catalog, "detuning", DELTA)
    for r in case_rows:
        print(r["case"], pair(r,"z_or_partial"), r["abs_difference_from_Fig3_as_listed"])


if __name__ == "__main__":
    main()
