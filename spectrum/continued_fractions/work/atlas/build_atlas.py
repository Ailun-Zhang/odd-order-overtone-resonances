"""Enumerate Kerr QNM products and write lossless nearest-pole CSV tables.

Run from any directory: python work/atlas/build_atlas.py
The signed target ID is the canonical mode ID, or its negative for -conj(w)
from the opposite m. Only the sign of a conjugate's real part is reversed.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
import gzip
import re
from dataclasses import dataclass
from functools import lru_cache
from math import factorial
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
import os
DATA = Path(os.environ.get("KERR_ATLAS_DATA", ROOT / "data"))
TOTAL_M = (0, 2, 4)
FORMS = ("++", "+-", "+++", "++-", "+--")
FORM_DEGREE = np.array([2, 2, 3, 3, 3])
REPORT_SPINS = (0., .7, .9, .99, .999)


def write_rows(path, rows, columns=None):
    rows = list(rows)
    if not rows and columns is None:
        raise ValueError(f"No output or header supplied for {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compressed_table(path, columns):
    """Arrow is a speed optimization. The NumPy fallback emits 17-digit floats."""
    try:
        import pyarrow as pa
        import pyarrow.csv as acsv
    except ImportError:
        with gzip.open(path, "wt", compresslevel=1, newline="") as file:
            file.write(",".join(columns) + "\n")
            formats = ["%d" if np.issubdtype(a.dtype, np.integer) else "%.17g"
                       for a in columns.values()]
            np.savetxt(file, np.column_stack(list(columns.values())), delimiter=",", fmt=formats)
    else:
        with gzip.open(path, "wb", compresslevel=1) as file:
            acsv.write_csv(pa.table(columns), file,
                           write_options=acsv.WriteOptions(batch_size=16384, quoting_style="none"))


@dataclass(frozen=True)
class Mode:
    id: int
    l: int
    m: int
    n: int
    family: str
    source: str

    @property
    def label(self):
        suffix = "" if self.family == "Sch" else f"/{self.family}"
        return f"({self.l},{self.m},{self.n}{suffix})"


class Spectrum:
    def __init__(self, data=DATA):
        self.data = Path(data)
        grid = np.genfromtxt(self.data / "spin_grid.csv", delimiter=",", names=True)
        self.chi = np.atleast_1d(grid["chi"])
        self.eps = np.atleast_1d(grid["eps"])
        canonical = []
        for l in range(2, 7):
            ms = range(-l, l + 1) if l <= 4 else (-4, -2, 0, 2, 4)
            for m in ms:
                for n in range(4):
                    canonical.append((l, m, n, "Sch", f"qnm_{l}{m}{n}.csv"))
        extra = []
        for path in self.data.glob("qnm_extra_*.csv"):
            match = re.fullmatch(r"qnm_extra_(\d+)_(-?\d+)_(\d+)_(.+)\.csv", path.name)
            if match is None:
                raise ValueError(f"Ambiguous extra branch name {path}")
            l, m, k = map(int, match.group(1, 2, 3))
            if k in range(4) and 2 <= l <= 6 and (l <= 4 or abs(m) in TOTAL_M):
                extra.append((l, m, k, match[4], path.name))
        self.modes = [Mode(0, 0, 0, 0, "sentinel", "")]
        self.modes.extend(Mode(i, *entry) for i, entry in enumerate(canonical + sorted(extra), 1))
        self.w = np.full((len(self.modes), len(self.chi)), np.nan + 1j*np.nan)
        self.w[0] = 0.
        self.A = self.w.copy()
        self.depth = np.zeros(self.w.shape, dtype=np.int32)
        self.dedup = []
        seen = {}
        for mode in self.modes[1:]:
            path = self.data / mode.source
            raw = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
            for item in raw:
                j = int(np.argmin(np.abs(self.chi - item["chi"])))
                if abs(self.chi[j] - item["chi"]) > 2e-12:
                    continue
                if abs(self.eps[j] - item["eps"]) > 2e-9:
                    raise ValueError(f"Inconsistent eps in {path.name} at {self.chi[j]}")
                w = complex(item["Re"], item["Im"])
                if not np.isfinite(w):
                    continue
                if w.imag >= 0.:
                    raise ValueError(f"Nondecaying frequency in {path.name} at {self.chi[j]}")
                key = (mode.l, mode.m, j)
                duplicate = next((i for i in seen.get(key, ())
                                  if abs(w - self.w[i, j]) < 2e-8), None)
                if duplicate is not None:
                    if mode.family == "Sch":
                        raise ValueError(f"Duplicate canonical roots {duplicate} and {mode} at {self.chi[j]}")
                    self.dedup.append(dict(chi=self.chi[j], omitted_id=mode.id, kept_id=duplicate,
                                           distance=abs(w - self.w[duplicate, j])))
                    continue
                self.w[mode.id, j] = w
                self.A[mode.id, j] = complex(item["A_re"], item["A_im"])
                for field in ("radial_depth", "depth"):
                    if field in raw.dtype.names:
                        self.depth[mode.id, j] = int(item[field])
                        break
                seen.setdefault(key, []).append(mode.id)
        # In Schwarzschild the selected positive-frequency pole is independent of m.
        # Use the m=0 value to remove roundoff as an arbitrary ranking tie-break.
        self.schwarz_spread = 0.
        k0 = np.flatnonzero(self.chi == 0.)
        if len(k0):
            zero = int(k0[0])
            ref = {(a.l, a.n): self.w[a.id, zero] for a in self.modes[1:]
                   if a.family == "Sch" and a.m == 0}
            for a in self.modes[1:]:
                if a.family != "Sch" or not np.isfinite(self.w[a.id, zero]):
                    continue
                delta = abs(self.w[a.id, zero] - ref[a.l, a.n])
                if delta > 1e-9:
                    raise ValueError(f"Broken Schwarzschild degeneracy for {a}: {delta}")
                self.schwarz_spread = max(delta, self.schwarz_spread)
                self.w[a.id, zero] = ref[a.l, a.n]
        self.l = np.array([a.l for a in self.modes], dtype=np.int16)
        self.m = np.array([a.m for a in self.modes], dtype=np.int16)
        self.parent = np.array([a.id for a in self.modes[1:] if a.l <= 4
                                and np.isfinite(self.w[a.id]).any()], dtype=np.int32)

    def targets(self, m):
        # Positive ancestry precedes mirror in exact distance ties.
        positive = [a.id for a in self.modes[1:] if a.m == m]
        negative = [-a.id for a in self.modes[1:] if a.m == -m]
        return positive + negative

    def target_label(self, tid):
        return ("mirror" if tid < 0 else "") + self.modes[abs(tid)].label


def oriented(frequency, tid):
    f = frequency[abs(tid)]
    return -f.conjugate() if tid < 0 else f


@lru_cache(None)
def magnetic_coupling(j1, m1, j2, m2, L):
    """Exact zero test for CG(j1,m1;j2,m2|L,m1+m2), using the Racah sum."""
    m = m1 + m2
    if not abs(j1 - j2) <= L <= j1 + j2 or abs(m) > L:
        return False
    lower = max(0, j2 - m1 - L, j1 + m2 - L)
    upper = min(j1 + j2 - L, j1 - m1, j2 + m2)
    if lower > upper:
        return False
    # A common positive denominator reduces the cancellation test to integer arithmetic.
    terms = []
    for k in range(lower, upper + 1):
        args = (k, j1 + j2 - L - k, j1 - m1 - k, j2 + m2 - k,
                L - j2 + m1 + k, L - j1 - m2 + k)
        terms.append(factorial(args[0]) * factorial(args[1]) * factorial(args[2])
                     * factorial(args[3]) * factorial(args[4]) * factorial(args[5]))
    from math import lcm
    common = lcm(*terms)
    return sum((-1)**k * (common // d) for k, d in enumerate(terms)) != 0


def support(la, ma, lb, mb, lc=0, mc=0):
    """Return triangle/magnetic allowed-L bit masks, with multiplicity on cubic paths."""
    tri = cg = 0
    mab = ma + mb
    for J in range(max(abs(la - lb), abs(mab)), la + lb + 1):
        first = magnetic_coupling(la, ma, lb, mb, J)
        for L in range(max(2, abs(mab + mc), abs(J - lc)), min(6, J + lc) + 1):
            tri |= 1 << L
            if first and magnetic_coupling(J, mab, lc, mc, L):
                cg |= 1 << L
    return tri, cg


class Catalog:
    def __init__(self, spec):
        parents = spec.parent
        ia, ib = np.triu_indices(len(parents))
        u, v = parents[ia], parents[ib]
        aaa, bbb, ccc, fff, mmm = [], [], [], [], []
        for f, form in enumerate(FORMS):
            if form == "++":
                a, b, c = u, v, np.zeros_like(v)
            elif form == "+-":
                a = np.repeat(parents, len(parents))
                b = np.tile(parents, len(parents))
                c = np.zeros_like(a)
            elif form == "+--":
                a = np.tile(parents, len(u))
                b, c = np.repeat(u, len(parents)), np.repeat(v, len(parents))
            else:
                a, b = np.repeat(u, len(parents)), np.repeat(v, len(parents))
                c = np.tile(parents, len(u))
            m = spec.m[a] + (1 if form[1] == "+" else -1)*spec.m[b]
            if len(form) == 3:
                m += (1 if form[2] == "+" else -1)*spec.m[c]
            keep = np.isin(m, TOTAL_M)
            if form == "+++":
                keep &= b <= c
            aaa.append(a[keep]); bbb.append(b[keep]); ccc.append(c[keep])
            fff.append(np.full(np.sum(keep), f, dtype=np.int8)); mmm.append(m[keep])
        self.a, self.b, self.c, self.form, self.m = (
            np.concatenate(x) for x in (aaa, bbb, ccc, fff, mmm))
        self.ids = np.arange(len(self.a), dtype=np.int32)
        self.order = FORM_DEGREE[self.form]
        self.sign_b = np.where(np.isin(self.form, (1, 4)), -1, 1).astype(np.int8)
        self.sign_c = np.where(np.isin(self.form, (3, 4)), -1, 1).astype(np.int8)
        # Encoded actual (l,m) pairs suffice for the angular test at every overtone.
        base = 128
        ka = spec.l[self.a].astype(np.int32)*16 + spec.m[self.a] + 7
        kb = spec.l[self.b].astype(np.int32)*16 + self.sign_b*spec.m[self.b] + 7
        kc = spec.l[self.c].astype(np.int32)*16 + self.sign_c*spec.m[self.c] + 7
        codes, inv = np.unique((ka*base + kb)*base + kc, return_inverse=True)
        allowed = []
        for code in codes:
            ab, z = divmod(int(code), base)
            x, y = divmod(ab, base)
            la, ma = divmod(x, 16); lb, mb = divmod(y, 16); lc, mc = divmod(z, 16)
            allowed.append(support(la, ma - 7, lb, mb - 7, lc, mc - 7))
        arr = np.asarray(allowed, dtype=np.uint8)
        self.triangle, self.magnetic = arr[inv].T

    def frequency(self, w):
        re = w[self.a].real + self.sign_b*w[self.b].real + self.sign_c*w[self.c].real
        im = w[self.a].imag + w[self.b].imag + w[self.c].imag
        return re + 1j*im

    def label(self, pid, spec):
        form = FORMS[self.form[pid]]
        return " ".join(sign + spec.modes[i].label for sign, i in
                        zip(form, (self.a[pid], self.b[pid], self.c[pid])))


def nearest(spec, cat, w, om, gate):
    """Minimize absolute distance. Retain positive-ancestry nearest independently."""
    mask = {"all": None, "triangle": cat.triangle, "magnetic": cat.magnetic}[gate]
    tid = np.zeros(len(om), dtype=np.int32)
    pos = np.zeros_like(tid)
    finite = np.isfinite(om)
    for m in TOTAL_M:
        idx = np.flatnonzero(finite & (cat.m == m))
        if not len(idx):
            continue
        wanted = om[idx]
        localmask = mask[idx] if mask is not None else None
        best = np.full(len(idx), np.inf)
        picked = np.zeros(len(idx), dtype=np.int32)
        targets = spec.targets(m)
        for t in targets:
            wt = oriented(w, t)
            if not np.isfinite(wt):
                continue
            dist = (wanted.real - wt.real)**2 + (wanted.imag - wt.imag)**2
            new = dist < best
            if localmask is not None:
                new &= (localmask & (1 << int(spec.l[abs(t)]))) != 0
            best[new] = dist[new]
            picked[new] = t
            if t > 0:
                pos[idx[new]] = t
        tid[idx] = picked
    signed_w = w[np.abs(tid)].copy()
    neg = tid < 0
    signed_w[neg] = -signed_w[neg].conjugate()
    signed_w[tid == 0] = np.nan + 1j*np.nan
    delta = om - signed_w
    qual = abs(delta) / (-signed_w.imag)
    return tid, pos, delta, qual


def ranked(spec, cat, spin, gate, om, hit, many=False):
    """Collapse equal observed frequency pairs including their m=0 mirror images."""
    tid, pos, delta, q = hit
    selected = np.flatnonzero(np.isfinite(q))
    # Deterministic representative: q first, then prefer positive product Re, then ID.
    order = selected[np.lexsort((selected, om[selected].real < 0., np.round(q[selected], 13)))]
    sets = [("order2", cat.order == 2), ("order3", cat.order == 3)]
    max_rank = 5 if many else 1
    if many:
        sets += [(f"form_{name}", cat.form == f) for f, name in enumerate(FORMS)]
        sets += [(f"order{n}_m{m}", (cat.order == n) & (cat.m == m))
                 for n in (2, 3) for m in TOTAL_M]
    rows = []
    for group, keep in sets:
        seen = set()
        for pid in order[keep[order]]:
            wt = om[pid] - delta[pid]
            # Magnitudes identify reflected pairs; rounding only groups ties for display.
            key = tuple(np.round([abs(om[pid].real), om[pid].imag, abs(wt.real), wt.imag], 12))
            if key in seen:
                continue
            seen.add(key)
            rows.append(dict(chi=spec.chi[spin], eps=spec.eps[spin], gate=gate, group=group,
                             rank=len(seen), product_id=pid, form=FORMS[cat.form[pid]], m=cat.m[pid],
                             product=cat.label(pid, spec), target_id=tid[pid],
                             target=spec.target_label(tid[pid]), positive_target_id=pos[pid],
                             omega_re=om[pid].real, omega_im=om[pid].imag,
                             delta_re=delta[pid].real, delta_im=delta[pid].imag, q=q[pid]))
            if len(seen) == max_rank:
                break
    return rows


def quadratic_tracks(spec, cat, rankings, extended=None):
    """Follow the fixed target of each global best quadratic seen on the grid."""
    pairs = {}
    for row in rankings:
        if row["group"] == "order2" and row["gate"].startswith("primary") and row["rank"] == 1:
            key = (row["product_id"], row["target_id"])
            pairs.setdefault(key, []).append(row["chi"])
    tracks = []
    freq = spec.w if extended is None else extended
    for (pid, tid), winners in pairs.items():
        form = FORMS[cat.form[pid]]
        a, b = cat.a[pid], cat.b[pid]
        om = freq[a] + (freq[b] if form[1] == "+" else -freq[b].conjugate())
        wt = oriented(freq, tid)
        in_census = np.isfinite(spec.w[a]) & np.isfinite(spec.w[b]) & np.isfinite(spec.w[abs(tid)])
        for j, (x, eps) in enumerate(zip(spec.chi, spec.eps)):
            delta = om[j] - wt[j]
            allowed = bool(cat.magnetic[pid] & (1 << int(spec.l[abs(tid)]))) if x == 0 else True
            tracks.append(dict(product_id=pid, product=cat.label(pid, spec), m=cat.m[pid],
                               target_id=tid, target=spec.target_label(tid), chi=x, eps=eps,
                               winner=int(x in winners), angular_allowed=int(allowed),
                               primary_census=int(in_census[j]),
                               omega_re=om[j].real, omega_im=om[j].imag, target_re=wt[j].real,
                               target_im=wt[j].imag, delta_re=delta.real, delta_im=delta.imag,
                               q=abs(delta)/(-wt[j].imag)))
    return tracks


def build(data, output):
    spec = Spectrum(data)
    cat = Catalog(spec)
    output.mkdir(exist_ok=True)
    by_spin = output / "atlas_by_spin"
    by_spin.mkdir(exist_ok=True)
    mode_rows = []
    for mode in spec.modes[1:]:
        active = spec.chi[np.isfinite(spec.w[mode.id])]
        mode_rows.append(dict(id=mode.id, l=mode.l, m=mode.m, n=mode.n, family=mode.family,
                              source=mode.source, active_points=len(active),
                              min_chi=min(active, default=""), max_chi=max(active, default="")))
    write_rows(output / "atlas_modes.csv", mode_rows)
    write_rows(output / "atlas_dedup.csv", spec.dedup, ["chi", "omitted_id", "kept_id", "distance"])
    compressed_table(output / "atlas_products.csv.gz", dict(product_id=cat.ids, form_code=cat.form,
                     m=cat.m, a=cat.a, b=cat.b, c=cat.c, triangle_mask=cat.triangle,
                     magnetic_mask=cat.magnetic))
    rankings, coverage = [], []
    for j, (x, eps) in enumerate(zip(spec.chi, spec.eps)):
        w = spec.w[:, j]
        om = cat.frequency(w)
        gate = "magnetic" if x == 0. else "all"
        hit = nearest(spec, cat, w, om, gate)
        tid, pos, delta, q = hit
        # Keep angular-forbidden but well-defined products at chi=0, marked with target 0.
        valid = np.isfinite(om)
        name = f"spin_{j:03d}.csv.gz"
        compressed_table(by_spin / name, dict(product_id=cat.ids[valid], target_id=tid[valid],
                         delta_re=delta[valid].real, delta_im=delta[valid].imag, q=q[valid],
                         positive_target_id=pos[valid]))
        requested = any(abs(x - s) < 1e-12 for s in REPORT_SPINS)
        mins = ranked(spec, cat, j, gate, om, hit, many=requested)
        for row in mins:
            row["gate"] = "primary_" + gate
        rankings.extend(mins)
        if requested:
            canon_w = w.copy()
            canon_w[[a.id for a in spec.modes[1:] if a.family != "Sch"]] = np.nan + 1j*np.nan
            canon_om = cat.frequency(canon_w)
            canon = nearest(spec, cat, canon_w, canon_om, gate)
            rankings.extend(ranked(spec, cat, j, "canonical_only", canon_om, canon))
            pt = pos.copy()
            pwt = w[pt].copy()
            pwt[pt == 0] = np.nan + 1j*np.nan
            pd = om - pwt
            positive = (pt, pt, pd, abs(pd)/(-pwt.imag))
            rankings.extend(ranked(spec, cat, j, "positive_targets_only", om, positive))
        if requested and x != 0.:
            for g in ("triangle", "magnetic"):
                other = nearest(spec, cat, w, om, g)
                rankings.extend(ranked(spec, cat, j, g, om, other, many=True))
        elif requested:
            other = nearest(spec, cat, w, om, "triangle")
            rankings.extend(ranked(spec, cat, j, "triangle", om, other, many=True))
        a = dict(grid_id=j, chi=x, eps=eps, filename="atlas_by_spin/" + name,
                 parents=np.sum(np.isfinite(w[spec.parent])), finite_product_rows=int(np.sum(valid)),
                 products_with_allowed_target=int(np.sum(tid != 0)))
        for m in TOTAL_M:
            ids = spec.targets(m)
            a[f"positive_targets_m{m}"] = sum(np.isfinite(w[t]) for t in ids if t > 0)
            a[f"mirror_targets_m{m}"] = sum(np.isfinite(w[-t]) for t in ids if t < 0)
        for f, form in enumerate(FORMS):
            a[f"form_{form}"] = int(np.sum(valid & (cat.form == f)))
        coverage.append(a)
        print(f"{j+1:3d}/{len(spec.chi)} chi={x:.12g} products={np.sum(valid)}", flush=True)
    write_rows(output / "atlas_rankings.csv", rankings)
    write_rows(output / "atlas_coverage.csv", coverage)
    write_rows(output / "atlas_quadratic_tracks.csv", quadratic_tracks(spec, cat, rankings))
    print(f"Catalog {len(cat.ids)}; rows {sum(r['finite_product_rows'] for r in coverage)}; "
          f"Schwarzschild spread {spec.schwarz_spread:.3g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args()
    build(args.data, args.out)
