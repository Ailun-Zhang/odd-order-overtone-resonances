"""Fit |h22|^2 h22 alongside both linear towers in the 0305 ringdown."""
import argparse,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def scan(path):
    with np.load(path,allow_pickle=False) as f:
        t=f['t'];mf=float(f['mf']);tau=t/mf;h=f['modes'][:,8]/mf
    def table(name):
        with (ROOT/name).open(encoding='utf8') as stream:return list(csv.DictReader(stream))
    inputs=table('nr_product_test/acquisition/data/qnm_0305_injection.csv')
    def w(r):return complex(float(r['Re']),float(r['Im']))
    wr=[complex(float(r[next(k for k in r if 're' in k.lower())]),float(r[next(k for k in r if 'im' in k.lower())])) for r in inputs[:8]]
    mix={int(r['n']):w(r) for r in table('nr_product_test/harmonic_content/work/qnm_harmonic_content.csv')
         if r['l']=='3' and r['m']=='2' and abs(float(r['chi'])-.692085)<1e-9}
    for depth in range(2,8):
        for start in (0,3,6,10,15):
            mask=(t>=start)&(t<=80)
            col=[np.exp(-1j*z*tau) for z in [*wr[:depth+1],mix[0],mix[1]]]+[abs(h)**2*h]
            X=np.column_stack(col)[mask];norm=np.linalg.norm(X,axis=0)
            fit=np.linalg.lstsq(X/norm,h[mask],rcond=None)[0]/norm;z=fit[-1]
            yield depth,start,z.real,z.imag,abs(z),np.angle(z,deg=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('frame',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.frame.is_file():p.error("Supply the SXS:BBH:0305 remnant-frame input from the acquisition and frame-preparation steps.")
    import sys
    f=a.output.open('w',encoding='utf8',newline='') if a.output else sys.stdout
    try:
        w=csv.writer(f,lineterminator='\n');w.writerow(['N','start_Mi','real','imag','abs','phase_deg']);w.writerows(scan(a.frame))
    finally:
        if a.output:f.close()
