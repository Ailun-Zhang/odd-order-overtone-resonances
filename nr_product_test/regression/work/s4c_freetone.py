"""S4c: where is the unmodelled content of h66?  Base model (N6 linear overtones, (7,6,0), const, h22 c, h22^3 with the
overtone corrections) plus ONE pure tone exp(-i w tau) with free complex frequency: grid search of the rms residual over
Re w in [1.55, 2.15], -Im w in [0.06, 0.36], refined around the minimum.  Candidates: (2,2,0)x(5,4,0), (3,2,0)x(4,4,0),
(2,2,0)^2(3,2,0), (7,6,1), (8,6,0), (8,8,0)xconj(2,2,0), (4,4,0)^2 conj(2,2,0).
Usage: python -B s4c_freetone.py <sim> [...]
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403
qnm8 = lambda S: qnm_table(round(S.chi, 6), [(8, 8, 0)])[(8, 8, 0)]
for name in sys.argv[1:]:
    S = Sim(name); P = Parents(S); W = S.W; w880 = qnm8(S)
    cand = {"(220)x(540)": W[(2, 2, 0)] + W[(5, 4, 0)], "(320)x(440)": W[(3, 2, 0)] + W[(4, 4, 0)], "(220)^2(320)": 2 * W[(2, 2, 0)] + W[(3, 2, 0)],
            "(761)": W[(7, 6, 1)], "(860)": W[(8, 6, 0)], "(880)xc(220)": w880 - np.conj(W[(2, 2, 0)]), "(440)^2c(220)": 2 * W[(4, 4, 0)] - np.conj(W[(2, 2, 0)]),
            "3w220": 3 * W[(2, 2, 0)], "(220)x(440)": W[(2, 2, 0)] + W[(4, 4, 0)]}
    print(f"== {name} chi_f {S.chi:.4f}: candidates " + "; ".join(f"{k} {v.real:.3f}{v.imag:+.3f}i" for k, v in cand.items()))
    for N6 in (3, 4):
        for t0 in (12, 16, 20, 24):
            msk = S.mask(t0); y = S.h(6, 6)[msk]; tau = S.tau[msk]
            base = np.column_stack(cols66(S, P, N6, "ot3"))[msk]
            def rms(w):
                X = np.column_stack([base, np.exp(-1j * w * (tau - tau[0]))]); s = np.linalg.norm(X, axis=0)
                c, *_ = np.linalg.lstsq(X / s, y, rcond=None); return np.sqrt(np.mean(abs(y - (X / s) @ c) ** 2)), c[-1] / s[-1]
            r0 = np.sqrt(np.mean(abs(y - base @ np.linalg.lstsq(base, y, rcond=None)[0]) ** 2))
            re = np.linspace(1.55, 2.15, 41); im = np.linspace(0.06, 0.36, 26)
            G = np.array([[rms(complex(a, -b))[0] for a in re] for b in im]); j, i = np.unravel_index(np.argmin(G), G.shape)
            best = complex(re[i], -im[j]); step = 0.01
            for _ in range(40):                                   # coordinate refinement
                trial = [best + dx + 1j * dy for dx in (-step, 0, step) for dy in (-step, 0, step)]
                vals = [rms(w)[0] for w in trial]; k = int(np.argmin(vals))
                if trial[k] == best:
                    step /= 2
                best = trial[k]
            rb, amp = rms(best)
            near = min(cand, key=lambda k: abs(cand[k] - best))
            cr = "  ".join(f"{k} {rms(v)[0]/r0:.2f}" for k, v in cand.items() if k in ("(220)x(540)", "(320)x(440)", "(220)^2(320)", "(761)", "(880)xc(220)", "(440)^2c(220)"))
            print(f"   N6={N6} t0={t0}: rms base {r0:.1e}; best free tone w = {best.real:.3f}{best.imag:+.3f}i (rms/base {rb/r0:.2f}, |amp at t0| {abs(amp):.1e}), nearest {near}; rms/base at candidates: {cr}")
