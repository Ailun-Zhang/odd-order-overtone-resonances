"""Solve the seven projected Zerilli equations with one common finite-part scale.

A raw component can have a logarithmic particular solution at future null
infinity. The added b*H*log(sigma), H(0)=1, selects finite part at sigma=1
in logarithmic units. The sum of the b coefficients vanishes.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True

import numpy as np
from numpy.polynomial import polynomial as poly
from split_source import NAMES, WORK, DATA, DRIVE
from sample import BOUNDS
from multidomain import MultiDomain
from frozen_source import apply_pencil
sys.path.insert(0, str(WORK/"bondi_parts"))
from endpoint import constants, regular_at_scri, scri_counter_source

GRIDS = {"c58":(58,12), "c63":(63,16), "c65":(65,20)}


def read_table(filename):
    with (DATA/filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def ccol(row, key=""):
    prefix = key+"_" if key else ""
    return complex(float(row[prefix+"re"]), float(row[prefix+"im"]))


def put(row, key, z):
    row[key+"_re"] = z.real
    row[key+"_im"] = z.imag


def write(filename, rows):
    with (DATA/filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def horizon_counter_source(sigma, k):
    y = 1-sigma
    return apply_pencil(sigma, -k*sigma/y, -k/y**2, -2*k/y**3)


class Inputs:
    def __init__(self, tag, horizon_tag="h21", endpoint_tag=""):
        self.tag = tag
        self.endpoint_tag = endpoint_tag
        self.g = MultiDomain(angle=GRIDS[tag][0], degree=GRIDS[tag][1], boundaries=BOUNDS)
        self.raw = {float(row["t"]):row for row in read_table(f"volume_nodes_{tag}.csv")}
        self.horizon = {}
        self.k = {}
        rows = read_table(f"volume_horizon_{horizon_tag}.csv")
        # The only nonzero horizon poles belong to the 00 exchange.  The
        # unreduced angular/time/radial grid independently checks these zeros.
        for name in NAMES + ["unsplit"]:
            co = {int(row["power_y"]):ccol(row) for row in rows if row["component"]==name}
            k = co[-2]/(1+4j*DRIVE) if name in ("00","unsplit") else 0j
            self.k[name] = k
            # Laurent projection of the horizon counterterm in this analytic disk.
            ny = 96
            rho = .22
            y = rho*np.exp(2j*np.pi*np.arange(ny)/ny)
            hco = np.fft.fft(horizon_counter_source(1-y,k))/ny
            if abs(co[-1]+hco[-1]*rho) > 1e-10:
                raise RuntimeError(f"uncancelled horizon pole in {name}")
            self.horizon[name] = ([co[j]+hco[j]/rho**j for j in range(22)])

    def sources(self, name, low=.021, high=.13, terms=11):
        g = self.g
        ep = "full" if name=="unsplit" else name
        k = self.k[name]
        result = np.zeros(len(g.t),complex)
        left = abs(g.sigma)<low
        right = abs(1-g.sigma)<high
        inner = ~(left|right)
        s = g.sigma[left]
        result[left] = (regular_at_scri(ep,s,terms,self.endpoint_tag)
                        + horizon_counter_source(s,k))
        s = g.sigma[right]
        result[right] = (poly.polyval(1-s,self.horizon[name])
                         + scri_counter_source(ep,s,self.endpoint_tag))
        s = g.sigma[inner]
        result[inner] = (np.array([ccol(self.raw[t],name) for t in g.t[inner]])
                         + scri_counter_source(ep,s,self.endpoint_tag)
                         + horizon_counter_source(s,k))
        return result

    def solve(self, low, high, terms):
        rows = []
        saved = {}
        for name in NAMES+["unsplit"]:
            f = self.sources(name, low, high, terms)
            solution = self.g.outgoing(DRIVE, self.g.source_rhs(f))
            ep = "full" if name=="unsplit" else name
            co = constants(ep, self.endpoint_tag)
            sqrt6 = np.sqrt(6)
            raw = sqrt6*(solution-co["c0"])
            contact = sqrt6*(co["c0"]+co["D"])
            total = raw+contact
            row = dict(grid=self.tag, component=name, scri_cut=low, horizon_cut=high,
                       scri_terms=terms, endpoint_tag=self.endpoint_tag)
            for key,z in [("raw_finite_strain",raw),("finite_bondi_lie",sqrt6*co["c0"]),
                          ("finite_bondi_contact",sqrt6*co["D"]),
                          ("assigned_strain",total),("log_slope",-sqrt6*co["log_sigma"])]:
                put(row,key,z)
            rows.append(row)
            saved[name] = f
        ref = ccol(rows[-1],"assigned_strain")
        gap = abs(sum(ccol(r,"assigned_strain") for r in rows[:-1])-ref)
        profile_gap = np.max(abs(sum(saved[n] for n in NAMES)-saved["unsplit"]))
        diag = dict(grid=self.tag, scri_cut=low,horizon_cut=high,scri_terms=terms,
                    endpoint_tag=self.endpoint_tag,
                    strain_linearity_error=gap, max_compact_source_linearity_error=profile_gap)
        put(diag,"total",ref)
        return rows, diag


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--grid", choices=GRIDS, required=True)
    p.add_argument("--horizon", default="h21")
    p.add_argument("--endpoint", default="")
    a = p.parse_args()
    obj = Inputs(a.grid, a.horizon, a.endpoint)
    out, checks = [], []
    for low, high, terms in ((.018,.12,11),(.021,.13,11),(.026,.145,10),(.018,.16,9)):
        rows, diag = obj.solve(low,high,terms)
        out.extend(rows)
        checks.append(diag)
    write(f"volume_channel_{a.grid}{a.endpoint}.csv",out)
    write(f"volume_checks_{a.grid}{a.endpoint}.csv",checks)
    for r in out[8:16]:
        print(r["component"],ccol(r,"assigned_strain"))
    print("first checks",checks[0],flush=True)

if __name__ == "__main__":
    main()

