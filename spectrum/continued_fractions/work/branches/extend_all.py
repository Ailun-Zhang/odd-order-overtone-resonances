"""Complete all 52 positive-m near-horizon continuations on the 53-spin grid."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from angular_check import ROOT
from label_quadratic_ancestors import schwarz_roots

DATA=ROOT/'data'
GRID=np.genfromtxt(DATA/'spin_grid.csv',names=True,delimiter=',')


def read(filename):
    with (DATA/filename).open(newline='') as f:
        return list(csv.DictReader(f))


def idx(a):
    j=int(np.argmin(abs(GRID['chi']-a)))
    if abs(a-GRID[j]['chi'])>5e-14: raise ValueError(a)
    return j


def key(r):
    return tuple(int(r[n]) for n in ('l','m','k'))


def omega(r):
    return complex(float(r['Re']),float(r['Im']))


def main():
    tracks=defaultdict(dict)
    for r in read('branch_tracks.csv'):
        tracks[key(r)][idx(float(r['chi']))]=dict(r,source='branch_tracks',forward_difference='')
    references=defaultdict(dict)
    for fn,default in [('quadratic_target_extension.csv',(6,2,3)),('atlas_quadratic_target_extensions.csv',None)]:
        for r in read(fn):
            label=default or key(r)
            r['source']=Path(fn).stem
            r['depth_shift']=r.get('depth_inversion_shift') or r.get('abs_change_N1200_to_3000')
            references[label][idx(float(r['chi']))]=r
    closure=defaultdict(dict)
    for r in read('branch_continuation_audit.csv'):
        closure[key(r)][idx(float(r['chi']))]=r
    overlap=0.
    reverse=0.
    for label,t in sorted(tracks.items()):
        assert set(t)==set(range(len(GRID)))
        for j,r in t.items():
            check=closure[label][j]
            diff=abs(omega(r)-omega(check))
            if diff>2e-9: raise ArithmeticError(('bidirectional identity',label,j,diff))
            fwd=float(check['forward_difference'])
            reverse=max(reverse,fwd)
            r['forward_difference']=fwd
            r['existing_csv_difference']=diff
            if float(check['previous_frequency_difference'])>2e-8:
                r['source']='corrected_bidirectional'
            ref=references[label].get(j)
            if ref:
                delta=abs(omega(r)-omega(ref))
                if delta>2e-9: raise ArithmeticError(('quadratic target audit',label,j,delta))
                overlap=max(overlap,delta)
    baseline={key(r):int(r['canonical_n']) for r in read('branch_crossids.csv') if r['canonical_n']}
    roots={l:schwarz_roots(l,{2:6,3:9,4:13,5:12,6:14}[l]) for l in range(2,7)}
    cols=['l','m','k','chi','eps','Re','Im','A_re','A_im','schwarzschild_n','canonical_n',
          'source','depth_shift','forward_difference','existing_csv_difference','canonical_difference']
    maxcanon=0.
    minother=np.inf
    used=set()
    with (DATA/'branch_extended_tracks.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore')
        out.writeheader()
        for label,t in sorted(tracks.items()):
            l,m,k=label
            assert set(t)==set(range(len(GRID)))
            n=int(np.argmin(abs(roots[l]-omega(t[0]))))
            if abs(roots[l][n]-omega(t[0]))>2e-9 or (l,m,n) in used:
                raise ArithmeticError(('Schwarzschild identification',label,n,roots[l][n],omega(t[0])))
            used.add((l,m,n))
            can=[read(f'qnm_{l}{m}{r}.csv') for r in range(4)]
            cn=baseline.get(label)
            if (n if n<=3 else None)!=cn: raise ArithmeticError(('canonical mismatch',label,n,cn))
            for j,r in sorted(t.items()):
                w=omega(r)
                diffs=[abs(omega(c[j])-w) for c in can]
                cdiff=diffs[cn] if cn is not None else ''
                if cn is None: minother=min(minother,min(diffs))
                else: maxcanon=max(maxcanon,cdiff)
                if (min(diffs)<2e-8)!=(cn is not None) or (cn is not None and cdiff>2e-8):
                    raise ArithmeticError(('final catalogue',label,j,diffs))
                out.writerow(dict(r,l=l,m=m,k=k,chi=GRID[j]['chi'],eps=GRID[j]['eps'],schwarzschild_n=n,
                                  canonical_n='' if cn is None else cn,canonical_difference=cdiff))
    print('rows',len(tracks)*len(GRID),'canonical max',maxcanon,'extra nearest',minother,
          'extension forward/back',reverse,'existing overlap',overlap)


if __name__=='__main__':
    main()
