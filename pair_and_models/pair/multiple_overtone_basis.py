"""Unit-normalized multi-overtone design, trapezoidal window and singular values of Table S13."""
import csv
from pathlib import Path
import numpy as np

tau=np.linspace(0,60,24001); w=np.ones_like(tau); w[0]=w[-1]=0.5

def kappa(cols):
    X=np.stack([c/np.sqrt(np.sum(w*abs(c)**2)) for c in cols],axis=1)*np.sqrt(w)[:,None]
    s=np.linalg.svd(X,compute_uv=False); return s[0]/s[-1]

def condition_numbers(omega):
    om=np.asarray(omega)
    drive=2*om[0]-om[0].conjugate()
    D=1j*(drive-om[1])
    u=[np.exp(-1j*z*tau) for z in om]
    v=np.exp(-1j*drive*tau);regular=(u[1]-v)/D
    return (kappa([u[0],u[1],v]),kappa([u[0],u[1],regular]),kappa(u+[v]),kappa(u+[regular]))

def calculate(spins):
    with (Path(__file__).resolve().parent/'data/qnm_22_tracks.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    for chi in spins:
        w={int(r['n']):complex(float(r['omega_re']),float(r['omega_im'])) for r in rows if abs(float(r['chi'])-chi)<1e-9}
        yield chi,*condition_numbers([w[n] for n in (0,1,2)])

if __name__=='__main__':
    import sys
    for row in calculate(map(float,sys.argv[1:])):print(' | '.join(f'{x:.10g}' for x in row))
