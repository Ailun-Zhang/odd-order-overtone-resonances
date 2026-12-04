"""Read back the published CSVs; verify coefficients, observer models, and local references."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import math
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def rows(name):
    with (DATA/f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def phasor(row, name):
    return complex(float(row[name+"_re"]), float(row[name+"_im"]))


def check_files():
    count = 0
    paths = sorted(DATA.glob("*.csv"))
    labels = {"site","seed","signal","case","study","field","basis","kind",
              "channel","waveform","nuisance","free_at_bound"}
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            assert len(set(header)) == len(header) and all(header), path
            n = 0
            for line in reader:
                assert len(line) == len(header), (path,n)
                for field,cell in zip(header,line):
                    if cell and field not in labels:
                        assert math.isfinite(float(cell)), (path,n,field,cell)
                n += 1
            assert n > 0, path
            count += n
    links = 0
    for doc in [ROOT/"README.md", *sorted((ROOT/"work").rglob("README.md"))]:
        content = doc.read_text(encoding="utf-8")
        for target in re.findall(r"\[[^\]\n]*\]\(([^)\n]+)\)", content):
            if "://" not in target and not target.startswith("#"):
                assert (doc.parent/target).resolve().exists(), (doc,target)
                links += 1
        columns = None
        for line in content.splitlines():
            if not line.startswith("|"):
                columns = None
            else:
                width = line.count("|")-1
                assert columns is None or columns==width, (doc,line)
                columns = width
    return len(paths), count, links


def check_exact():
    a = .6617375231053604-.0770178681454097j
    s0, s1 = -.5-2.1j, -1.5-2.1j
    odd = 3*abs(a)**2*a/(2*s1+3)
    derivative = -(s0**2+2*abs(s0)**2)*abs(a)**2*a/(2*s1)
    fits = rows("exact_coefficients")
    waves = rows("exact_waveforms")
    for r in fits:
        which,seed,side = r["case"],r["seed"],int(r["side"])
        expected = side*odd if which=="cube_odd" else 0j
        assert abs(phasor(r,"N_pred")-expected)<2e-14
        if expected:
            assert abs(phasor(r,"N_fit")/expected-1)<.0015
        else:
            assert abs(phasor(r,"N_extended"))<3e-6
        sel = [w for w in waves if w["side"]==r["side"] and w["seed"]==seed
               and w[which+"_model_with"]]
        signal=np.array([float(w[which]) for w in sel])
        for suffix in ("with","without"):
            model=np.array([float(w[which+"_model_"+suffix]) for w in sel])
            measured=np.linalg.norm(signal-model)/np.linalg.norm(signal)
            assert abs(measured-float(r["rel_rms_"+suffix]))<3e-11
    group=rows("derivative_summary")
    for r in group:
        expect=derivative*np.tanh(float(r["x"]))
        assert abs(phasor(r,"N_pred")-expect)<2e-14
        assert abs(phasor(r,"N")/expect-1)<1.1e-5
    assert max(abs(float(r["difference"])) for r in rows("derivative_radial"))<6e-9
    return odd


def check_detuning():
    table = rows("detuning_scan")
    small=[]
    for r in table:
        w0,w1=phasor(r,"w0"),phasor(r,"w1")
        delta=2*w0-w0.conjugate()-w1
        d=abs(delta)/(-w1.imag)
        assert abs(d-float(r["d"]))<4e-14
        n=phasor(r,"N")
        assert abs(n/phasor(r,"N_resolvent")-1)<1.2e-9
        if not float(r["eta"]):
            assert not r["split_w1_re"] and abs(n-int(r["side"])*.375/(-4.2j))<1e-10
            continue
        co,c1=phasor(r,"split_Omega"),phasor(r,"split_w1")
        assert abs(1j*delta*co/n+1)<1e-7
        assert abs(c1+co-phasor(r,"B"))<2e-8
        if int(r["side"])==1 and float(r["eta"])>0 and d<.0031:
            small.append((d,abs(co)))
    slope=np.polyfit(*np.log(small).T,1)[0]
    assert abs(slope+1)<.003
    assert max(abs(float(r["psi3_left"])+float(r["psi3_right"]))
               for r in rows("detuning_waveforms"))<1e-12
    return slope


def check_schwarzschild():
    spec=[r for r in rows("schw_spectrum") if int(r["degree"])==40]
    w0,w1 = [phasor(r,"omega_cf") for r in spec[:2]]
    assert abs(phasor(spec[1],"omega_spectral")-w1)<2e-10
    d=abs(2*w0-w0.conjugate()-w1)/(-w1.imag)
    assert abs(d-.069341948215)<2e-12
    full=[r for r in rows("schw_observer_fits") if float(r["dx"])==.01 and
          float(r["start"])==6 and r["nuisance"]=="primary" and r["waveform"]=="full_real"]
    assert len(full)==4
    assert max(abs(phasor(r,"N")/phasor(r,"N_pred")-1) for r in full)<.006
    for r in rows("schw_observer_waveforms"):
        assert abs(float(r["psi3"])-2*(phasor(r,"omega_harmonic")+
                   phasor(r,"third_harmonic")).real)<1e-14
    null=[r for r in rows("schw_scri_fits") if float(r["lo"])==6 and
          float(r["hi"])==20 and int(r["tail_terms"])==4]
    assert len(null)==2 and max(float(r["relative_N_error"]) for r in null)<.008
    # A separate frequency sweep of the PDE; only one row has the physical drive.
    projected=rows("schw_projected_evolutions")
    assert sum(int(r["physical_drive"]) for r in projected)==1
    assert all(abs(phasor(r,"N_projected")/phasor(r,"N_expected")-1)<5e-8
               for r in projected)
    seeds=rows("schw_seeds_waveforms")
    reference={}
    for r in seeds:
        key=(float(r["x"]),float(r["t"]))
        linear=float(r["psi1"])
        assert abs(linear-sum(float(r["psi1_n"+str(j)]) for j in range(3)))<2e-14
        for channel in ("odd","derivative"):
            cubic=float(r["psi3_"+channel])
            assert abs(.1*linear+.001*cubic-float(r["psi_a0p1_"+channel]))<2e-14
            cycle=float(r["psi3_"+channel+"_cycled"])
            prior=reference.setdefault((*key,channel),cycle)
            assert abs(cycle-prior)<3e-14
    central=[r for r in rows("schw_seeds_fits") if float(r["dx"])==.01 and
             float(r["start"])==6 and r["a"] in ("","0.05")]
    assert len(central)==8 and max(float(r["cycled_N_relative_error"]) for r in central)<.006
    for r in central:
        if r["a"]:
            assert abs(phasor(r,"delta_omega")/phasor(r,"linearized_full")-1)<.021
    return d


if __name__=="__main__":
    files, samples, links=check_files()
    print(f"{files} CSVs, {samples} data rows, {links} live local document links")
    print("PT odd cubic prediction", check_exact())
    print("PT split-coefficient log slope", check_detuning())
    print("Scalar Schwarzschild normalized detuning", check_schwarzschild())
