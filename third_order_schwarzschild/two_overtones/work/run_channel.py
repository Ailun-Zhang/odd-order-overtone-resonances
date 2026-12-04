"""Compare reference and coarse contour grids for one cubic channel. Append the field residuals and grid comparison to channel_table.md."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CHANNEL_TABLE = ROOT / "channel_table.md"
GRIDS = {"ref": (60, 16, 10, 24, .021, .23), "coarse": (63, 11, 9, 18, .023, .21)}


def append(numbers, interpretation):
    with CHANNEL_TABLE.open("a", encoding="utf-8") as file:
        file.write(f"\n{numbers}\n\n{interpretation}\n")


def cmplx(z):
    return f"{z.real:.10f}{z.imag:+.10f}i"


def read(name):
    with (DATA / name).open() as file:
        return list(csv.DictReader(file))


def entry(row, prefix):
    return complex(float(row[prefix + "_re"]), float(row[prefix + "_im"]))


def run(kind, channel):
    if kind == "fields":
        filename = f"fields_{channel}.csv"
        command = ["work/check_fields.py", channel]
    else:
        angle, degree, angular, points, rho, horizon = GRIDS[kind]
        filename = f"result_{channel}_{kind}.csv"
        command = ["work/compute_channel.py", channel, "--tag", kind, "--angle", angle,
                   "--degree", degree, "--angular", angular, "--points", points,
                   "--rho", rho, "--h-radius", horizon, "--primary-only"]
    subprocess.run([sys.executable, "-B", *map(str, command)], cwd=ROOT, check=True)
    rows = read(filename)
    link = f"[{kind} data](data/{filename})"
    if kind == "fields":
        e = max(float(r["relative_binary_einstein"]) for r in rows)
        b = max(float(r["relative_cubic_bianchi"]) for r in rows)
        sectors = len({(r["pair"], r["ell"], r["m"]) for r in rows})
        return (f"**{channel} residuals.** Second-order Einstein `{e:.3e}`, cubic Bianchi `{b:.3e}`.",
                f"These relative maxima cover {sectors} exchange sectors at r/M = 3.25, 4 and 6.5. {link}")
    z, ratio = entry(rows[0], "z"), entry(rows[0], "ratio")
    label = "Reference" if kind == "ref" else "Coarse"
    return (f"**{channel}, {label.lower()} grid.** `z = {cmplx(z)}`, `z/z_KY = {cmplx(ratio)}`.",
            f"The {angle}-degree contour includes the direct cubic and all exchanges at the physical drive. {link}")


def main(channel):
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(run, k, channel) for k in ("fields", *GRIDS)]
        for future in as_completed(futures):
            append(*future.result())
    ref, coarse = [entry(read(f"result_{channel}_{k}.csv")[0], "z") for k in GRIDS]
    marker = entry(read(f"result_{channel}_ref.csv")[0], "fig")
    append(f"**{channel} comparison.** `|z_ref-z_coarse| = {abs(ref-coarse):.5e}`, "
           f"`|z_ref-z_KY| = {abs(ref-marker):.5e}`.",
           "The first difference measures the observed grid sensitivity in complex modulus.")


if __name__ == "__main__":
    main(sys.argv[1])
