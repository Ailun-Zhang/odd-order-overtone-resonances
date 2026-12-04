"""Reacquire public calibrations. Run once to refresh the supplied, offline inputs."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

import fitz
import h5py
import numpy as np
import requests
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from ringdown import frequency


DATA = Path(__file__).resolve().parents[2] / "data"
KY = "https://arxiv.org/pdf/2610.20547v1"
SXS_KEY = "SXS:BBH:0305/Lev6/rhOverM_Asymptotic_GeometricUnits_CoM.h5"
SXS = "https://zenodo.org/records/1215528/files/" + quote(SXS_KEY, safe="") + "?download=1"
O5 = "https://dcc.ligo.org/public/0203/T2500310/002/O5StrainCurves_freqabc.txt"
VIRGO = "https://dcc.ligo.org/public/0165/T2000012/002/avirgo_O5high_NEW.txt"
CE = "https://dcc.cosmicexplorer.org/public/0163/T2000017/009/ce_sensitivity.zip"
ET = "https://raw.githubusercontent.com/CosmoStatGW/gwfast/master/psds/ET-0000A-18.txt"
REMNANT_MASS = .9520  # SXS in initial mass units, Giesler et al., Sec. III.


def get(url):
    if url in (KY, SXS):
        path = _RELEASE_ROOT / ('pair_and_models/pair/work/digitize/ky_v1.pdf' if url==KY else 'external_data/calibration/strain.h5')
        if not path.is_file():
            raise SystemExit('Run python fetch_data.py comparison and python fetch_data.py calibration from the release root')
        return path.read_bytes()
    r = requests.get(url, timeout=90)
    r.raise_for_status()
    return r.content


def phases_from_cubic_trace(drawings, mags):
    """Recover two phases from Fig. 9 using the six tabulated complex couplings."""
    def plot_trace(seq, zero_tick, plus_tick):
        items = drawings[seq]["items"]
        points = [item[1] for item in items]+[items[-1][2]]
        x = np.array([p.x for p in points])
        y = np.array([p.y for p in points])
        zero, step = drawings[zero_tick]["rect"].y0, drawings[plus_tick]["rect"].y0
        return 12*(x-x[0])/(x[-1]-x[0]), .2*(zero-y)/(zero-step)
    t,r = plot_trace(33,23,27)
    t2,i = plot_trace(84,74,78)
    assert np.array_equal(t,t2)
    trace = r + 1j*i
    w = [frequency(.692085,2,n,seed,1600,20) for n,seed in
         enumerate([.5291-.0811j,.5174-.2452j])]
    triples = [(0,0,0),(0,0,1),(0,1,0),(0,1,1),(1,1,0),(1,1,1)]
    z = [.233595+.065330j,.096999+.039882j,.340243+.023463j,
         .107680+.018397j,.120259-.042836j,.032206-.014807j]
    partial = np.array([coef*mags[a]*mags[b]*mags[c]*np.exp(
        -1j*(w[a]+w[b]-w[c].conjugate())*t/REMNANT_MASS)
        for coef,(a,b,c) in zip(z,triples)])
    rel = np.array([a+b-c for a,b,c in triples])
    def evaluate(phi):
        wave = np.exp(1j*phi*rel)@partial
        theta0 = np.angle(np.vdot(wave,trace))
        return np.linalg.norm(trace-np.exp(1j*theta0)*wave)/np.linalg.norm(trace), theta0
    grid = np.linspace(-np.pi,np.pi,361,endpoint=False)
    step = 2*np.pi/len(grid)
    vals = np.array([evaluate(p)[0] for p in grid])
    candidates = [minimize_scalar(lambda p:evaluate(p)[0],bounds=(p-step,p+step),
                                  method="bounded",options={"xatol":1e-13})
                  for j,p in enumerate(grid) if vals[j]<vals[j-1] and vals[j]<vals[(j+1)%len(vals)]]
    best = min(candidates, key=lambda sol:sol.fun)
    error, theta0 = evaluate(best.x)
    assert error<1e-4
    return {"theta220_rad":theta0, "theta221_minus_theta220_rad":best.x,
            "fig9_phase_fit_rel_waveform_error": error}


def calibration():
    paper = get(KY)
    doc = fitz.open(stream=paper, filetype="pdf")
    page = doc[8]
    drawings = {d["seqno"]: d for d in page.get_drawings()}
    # The y-coordinate increases downward. Grid lines 123 and 119 mark
    # magnitudes 1 and 0.01 in Fig. 10. The three solid colors were checked
    # against the rendered legend. The dashed black line (241) is the NR norm.
    y_one = drawings[123]["rect"].y0
    decade = (drawings[119]["rect"].y0 - y_one)/2
    labels = {"A220": 228, "A221": 229, "cubic": 230, "NR": 241}
    amplitudes = {}
    for name, n in labels.items():
        item = drawings[n]["items"][0]
        assert item[0] == "l" and abs(item[1].x-103.01875)<.001
        amplitudes[name] = 10**((y_one-item[1].y)/decade)
    measured = amplitudes["cubic"]/amplitudes["A220"]**3
    assert abs(measured/abs(.233595+.065330j)-1)<.0002
    amplitudes.update(phases_from_cubic_trace(drawings,[amplitudes["A220"],amplitudes["A221"]]))
    print("KY v1 PDF sha256", hashlib.sha256(paper).hexdigest(), "pages", len(doc),
          "p.9 characters",len(page.get_text()), "Fig.10 amplitudes at 3M", amplitudes)
    with (DATA/"response_ky_calibration.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["time_after_peak_Minitial",*amplitudes.keys()])
        writer.writeheader()
        writer.writerow({"time_after_peak_Minitial": 3, **amplitudes})

    public = get(SXS)
    print("SXS Lev6 input sha256",hashlib.sha256(public).hexdigest())
    with h5py.File(BytesIO(public), "r") as h5:
        arr = h5["Extrapolated_N2.dir/Y_l2_m2.dat"][:]
    t, h = arr[:,0], (arr[:,1]+1j*arr[:,2])/REMNANT_MASS
    fit = CubicSpline(t,h)
    j = np.argmax(abs(h))
    # Shift to the |h22| peak without assuming a sample lies exactly there.
    peak = minimize_scalar(lambda p: -abs(fit(p)),bounds=(t[j-1],t[j+1]),
                           method="bounded", options={"xatol":1e-11}).x
    rel_t = np.arange(2401)/40.
    y = fit(peak+rel_t)
    fignr = drawings[241]["items"]
    pts = [i[1] for i in fignr]+[fignr[-1][2]]
    fig_time = [3+12*(p.x-pts[0].x)/(pts[-1].x-pts[0].x) for p in pts]
    fig_mag = np.array([10**((y_one-p.y)/decade) for p in pts])
    diff = np.abs(abs(fit(peak+np.array(fig_time)))/fig_mag-1)
    print("Old archive vs K-Y Fig.10 NR magnitudes 3-15M max/median fraction",np.max(diff),np.median(diff))
    assert np.max(diff)<.015
    np.savetxt(DATA/"response_nr22.csv",np.column_stack((rel_t,y.real,y.imag)),delimiter=",",
               fmt="%.14g",header="t_after_peak_Minitial,rh22_over_Mf_re,rh22_over_Mf_im",comments="")


def noise_curves():
    raw = {name:get(source) for name,source in (("O5_LIGO",O5),("O5_Virgo",VIRGO),("CE40",CE),("ET_D",ET))}
    for name,value in raw.items():
        print(name,"sha256",hashlib.sha256(value).hexdigest())
    with ZipFile(BytesIO(raw["CE40"])) as z:
        raw["CE40"] = z.read("ce_sensitivity/cosmic_explorer_strain.txt")
    with (DATA/"response_design_asd.csv").open("w",newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["design", "f_Hz", "strain_ASD_per_sqrt_Hz"])
        for name,source in raw.items():
            is_ligo = name=="O5_LIGO"
            xy = np.loadtxt(BytesIO(source),skiprows=int(is_ligo),usecols=(0,3 if is_ligo else 1))
            # Keep one neighboring tabular point on either side of our integration bands.
            keep = (xy[:,0]>=4.5)&(xy[:,0]<=4300)
            wr.writerows((name,*row) for row in xy[keep])


if __name__ == "__main__":
    calibration()
    noise_curves()
