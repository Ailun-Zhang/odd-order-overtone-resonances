"""Independent check of the three 22 cubic detunings with the installed qnm package, or read the shipped Leaver tracks."""
import argparse,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main(independent):
    spins=(0,.7,.9,.99,.999)
    if independent:
        try:from qnm.spinsequence import KerrSpinSeq
        except ImportError:raise SystemExit('The optional independent calculation needs the qnm Python package. Omit --independent for the stored Leaver calculation.')
        seqs=[KerrSpinSeq(s=-2,l=2,m=2,n=n,a_max=.9995,delta_a=1e-3,delta_a_min=1e-6,delta_a_max=2e-3) for n in range(4)]
        for seq in seqs:seq.do_find_sequence()
        get=lambda n,c:seqs[n](a=c)[0]
    else:
        q={}
        for n in range(4):
            with (ROOT/'spectrum/continued_fractions/data'/f'qnm_22{n}.csv').open(encoding='utf8') as f:
                for r in csv.DictReader(f):q[n,float(r['chi'])]=complex(float(r['Re']),float(r['Im']))
        get=lambda n,c:q[n,c]
    for c in spins:
        om=[get(n,c) for n in range(4)]
        print(c,*[abs(om[a]+om[b]-om[j].conjugate()-om[t])/-om[t].imag for a,b,j,t in [(0,0,0,1),(0,1,0,2),(0,1,1,3)]])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--independent',action='store_true');main(p.parse_args().independent)
