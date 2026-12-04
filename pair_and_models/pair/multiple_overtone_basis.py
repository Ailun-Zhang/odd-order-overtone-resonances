"""Condition numbers for unit-norm columns, integrated on 0 <= t <= 60 M_f."""
import csv
from pathlib import Path
import numpy as np

def condition_numbers(omega,duration=60.):
    w0,w1,w2=omega
    drive=2*w0-w0.conjugate()
    roots=np.array([w0,w1,drive,w2])
    power=1j*(roots[:,None].conjugate()-roots[None,:])
    gram=np.expm1(duration*power)/power
    split=np.eye(4,dtype=complex)
    regular=split.copy()
    # Unit normalization removes the magnitude of the nonzero detuning D.
    regular[:,2]=[0,1,-1,0]
    cond=[]
    for n in (3,4):
        for basis in (split[:,:n],regular[:,:n]):
            g=basis.conj().T@gram@basis
            norm=np.sqrt(g.diagonal().real)
            eig=np.linalg.eigvalsh(g/norm[:,None]/norm)
            cond.append(np.sqrt(eig[-1]/eig[0]))
    return cond

def calculate(spins):
    with (Path(__file__).resolve().parent/'data/qnm_22_tracks.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    for chi in spins:
        w={int(r['n']):complex(float(r['omega_re']),float(r['omega_im'])) for r in rows if abs(float(r['chi'])-chi)<1e-9}
        if not {0,1,2}<=w.keys():raise ValueError(f"No three-mode track at spin {chi:g}")
        yield chi,*condition_numbers([w[n] for n in (0,1,2)])

if __name__=='__main__':
    import sys
    print("chi | split | regular | split including n=2 | regular including n=2")
    for r in calculate(map(float,sys.argv[1:])):print(" | ".join(f"{v:.8g}" for v in r))
