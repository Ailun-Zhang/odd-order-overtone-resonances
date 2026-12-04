"""Read compact numerical records in the order of the Letter."""
import argparse
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def rows(path):
    with (ROOT/path).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def spectrum():
    print("spin   ell    Leaver d    photon-orbit d")
    for r in rows("spectrum/ladder/data/eikonal_comparison.csv"):
        if float(r["chi"])==.7:
            print(f"{float(r['chi']):.2f}    {r['ell']:>2}    {float(r['exact_gap_over_gamma1']):.6f}    {float(r['wkb_gap_over_wkb_gamma1']):.6f}")
    print("1-spin       100000 d (MST)")
    for r in rows("spectrum/ladder/data/zdm_mst.csv"):
        print(f"{float(r['one_minus_chi']):.1e}       {1e5*float(r['relative']):.6f}")

def models():
    for r in rows("pair_and_models/barrier/data/exact_coefficients.csv"):
        if r["side"]=="1" and r["seed"]=="localized":
            print(r["case"], "prediction",complex(float(r["N_pred_re"]),float(r["N_pred_im"])),
                  "extended fit",complex(float(r["N_extended_re"]),float(r["N_extended_im"])))
    print("Scalar amplitude fraction |pole|/(|pole|+|remainder|)")
    for r in rows("pair_and_models/scalar_kerr/data/physical_response.csv"):
        if r["m"]=="2" and r["n"]=="1" and float(r["a"])<=.901:
            print(f"spin {float(r['a']):.3f}  pole fraction = {float(r['pole_fraction_amplitude']):.5f}")

def schwarzschild():
    r=rows("third_order_schwarzschild/bondi/data/contributions.csv")
    z=sum(complex(float(x["assigned_strain_re"]),float(x["assigned_strain_im"])) for x in r if x["role"]=="summand")
    print(f"Seven Bondi contributions sum to {z:.9f}")
    td=rows("third_order_schwarzschild/evolution/data/measurement_summary.csv")[0]
    print(f"Time evolution, {td['n']} windows   {complex(float(td['median_re']),float(td['median_im'])):.8f}   largest excursion {float(td['max_complex_excursion']):.6f}")

def nr():
    directory="nr_product_test/regression/figure_data/"
    extended={r["simulation"]:r for r in rows(directory+"final_table.csv")}
    print("Simulation             spin     paper |Z|/theory    phase (deg)    extended |Z|/theory")
    for r in rows(directory+"paper_table.csv"):
        other=extended[r["simulation"]]
        print(f"{r['simulation']:20s} {float(r['chi_f']):.5f}      {float(r['final_over_theory']):.4f}         {float(r['final_minus_theory_arg_deg']):+.2f}            {float(other['final_over_theory']):.4f}")

def fits():
    p=ROOT/"overtone_fits/calibration/work/plug_z_direct_mixed_final.txt"
    print(p.read_text(encoding="utf8").split("LISA regular-basis")[0].strip())

def lisa():
    r=rows("lisa/rates.csv")
    print("Population   mergers/yr    harmonic/yr (q<1.5)    cubic/yr (q<1.5)")
    for x in r:
        print(x["model"],x["mergers_per_year"],x["harmonic_per_year"],x["cubic_per_year"])

def horizon():
    for r in rows("pair_and_models/scalar_kerr/data/matched_phase_extrema.csv"):
        print(f"ell=m={r['ell_m']}  {r['quantity']}  min {float(r['min']):.7g}  max {float(r['max']):.7g}")
    print("The subleading unreflected gravitational drive still requires the wave-zone and Bondi endpoint projection.")

if __name__=="__main__":
    choices={f.__name__:f for f in (spectrum,models,schwarzschild,nr,fits,lisa,horizon)}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic",choices=choices)
    choices[parser.parse_args().topic]()
