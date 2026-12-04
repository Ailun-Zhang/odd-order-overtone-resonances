"""Cross-identify the two continuations; publish only extra near-horizon modes."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import numpy as np
from angular_check import ROOT
from trace_zdms import MULTIPOLES


def values(rows):
    return rows['Re']+1j*rows['Im']


if __name__=='__main__':
    data=ROOT/'data'
    tracks=np.genfromtxt(data/'branch_tracks.csv',delimiter=',',names=True)
    with (data/'branch_crossids.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['l','m','k','canonical_n','extra_on_chi_ge_0p975','chi_min_traced',
                      'max_abs_diff_to_same_n_on_overlap','nearest_n_at_endpoint',
                      'nearest_canonical_distance_at_endpoint','largest_depth_shift_in_atlas_window'])
        for l,m in MULTIPOLES:
            canonical=[np.genfromtxt(data/f'qnm_{l}{m}{n}.csv',delimiter=',',names=True) for n in range(4)]
            for k in range(4):
                track=np.sort(tracks[(tracks['l']==l)&(tracks['m']==m)&(tracks['k']==k)],order='chi')
                active=track[track['chi']>=.975]
                diffs=[]
                for t in canonical:
                    common,ind,it=np.intersect1d(active['chi'],t['chi'],return_indices=True)
                    assert len(common)==len(active)
                    diffs.append(abs(values(active[ind])-values(t[it])))
                d=np.array(diffs)
                q=int(np.argmin(d[:,-1]))
                match=bool(d[q,-1]<2.e-8)
                assert (d[q].max()<2.e-8) if match else (d.min()>2.e-8), (l,m,k,q,d.min(),d.max())
                if not match:
                    dest=data/f'qnm_extra_{l}_{m}_{k}_ZDM.csv'
                    cols=['chi','eps','Re','Im','A_re','A_im','depth_shift','depth']
                    np.savetxt(dest,np.column_stack([active[c] for c in cols]),fmt='%.17g',delimiter=',',
                               comments='',header=','.join(cols))
                out.writerow([l,m,k,q if match else '',int(not match),min(track['chi']),
                              max(d[q]) if match else '',q,d[q,-1],max(active['depth_shift'])])
                print(l,m,k,'n =',q if match else 'extra','diff',d[q,-1])
