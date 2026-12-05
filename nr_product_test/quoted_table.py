"""Rebuild the eight-row quoted product-regression table from complex fit samples.
The quoted estimator fixes the 001 correction and omits 011 and 002. Use --frames
to repeat the regressions on the primary, lower-resolution and second-radius strains.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WORK=HERE/'regression/work'
sys.path.insert(0,str(ROOT))
from couplings._regression import paper_reference
from couplings.product_test import product_test

HEADER=('simulation binary chi_f Mf_over_M recorded_abs_Z66 recorded_arg_deg final_estimator '
        'final_abs_Z66 final_err_abs final_abs_lo68 final_abs_hi68 final_arg_deg final_err_arg_deg '
        'final_arg_lo68 final_arg_hi68 theory_re theory_im theory_abs theory_arg_deg '
        'final_over_theory final_minus_theory_arg_deg').split()
SAMPLES='simulation binary variant chi mf mixing_depth overtone_depth start real imag'.split()

def measure(frames):
    sys.path.insert(0,str(WORK))
    from common import ORDER,SIMS
    for tag in ORDER:
        binary,primary,variants,_=SIMS[tag]
        for role,name in zip(('primary','lower resolution','second radius'),(primary,*variants),strict=True):
            path=frames/name
            if not path.is_file():
                raise SystemExit(f'Missing {name}. Acquire sxs-{tag} with fetch_data.py, then run python -B nr_product_test/prepare_frames.py {tag}.')
            with np.load(path,allow_pickle=False) as data:
                c,mf=float(data['chi']),float(data['mf'])
                h={(l,m):data['modes'][:,l*(l+1)+m] for l,m in ((2,2),(3,2),(3,3),(4,4),(5,4),(6,6))}
                for depth in ((1,2) if role=='primary' else (1,)):
                    fit=product_test(data['t'],h,mf,c,mixing_depth=depth,edition='paper')
                    for n,ss in zip(fit.overtone_depths,fit.samples.reshape(-1,len(fit.start_times)),strict=True):
                        for t,z in zip(fit.start_times,ss,strict=True):
                            yield [tag,binary,role,c,mf,depth,n,t,z.real,z.imag]

def save(p,header,items,ending='\n'):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator=ending);w.writerow(header);w.writerows(items)

def summarize(data):
    groups=defaultdict(dict);meta={}
    for r in data:
        tag=r['simulation'];key=r['variant'],int(r['mixing_depth'])
        sample=int(r['overtone_depth']),float(r['start'])
        fits=groups[tag].setdefault(key,{})
        if sample in fits:raise ValueError(f'Duplicate fit {tag} {key} {sample}')
        fits[sample]=complex(float(r['real']),float(r['imag']))
        info=r['binary'],float(r['chi']),float(r['mf'])
        if key in meta.setdefault(tag,{}) and meta[tag][key]!=info:raise ValueError('Inconsistent frame parameters')
        meta[tag][key]=info
    early=json.loads((WORK/'s6_final.json').read_text(encoding='utf8'))
    for tag,g in groups.items():
        def ensemble(role,depth):
            key=role,depth
            if g[key].keys()!=g['primary',1].keys():raise ValueError(f'Incomplete ensemble: {tag} {role}')
            a=np.asarray(list(g[key].values()))
            ref=paper_reference(meta[tag][key][1])
            ratios=a/ref
            center=complex(np.median(ratios.real),np.median(ratios.imag))
            return center,ref,np.percentile(np.abs(ratios),[16,84]),np.percentile(np.angle(ratios,deg=True),[16,84])
        base,ref,mag,phase=ensemble('primary',1)
        binary,c,mf=meta[tag]['primary',1]
        var=max(abs(ensemble(role,1)[0]-base) for role in ('lower resolution','second radius'))
        deep=ensemble('primary',2)[0]
        ang=lambda z:np.angle(z,deg=True)
        em=abs(ref)*np.linalg.norm([np.ptp(mag)/2,var,abs(deep)-abs(base)])
        ep=np.linalg.norm([np.ptp(phase)/2,np.degrees(var),ang(deep)-ang(base)])
        z=base*ref;other=complex(*early[tag]['recorded'])
        name=('SXS:BBH:' if tag=='0305' else 'SXS:BBH_ExtCCE:')+tag
        yield [name,binary,f'{c:.6f}',f'{mf:.6f}',f'{abs(other):.5f}',f'{ang(other):.2f}','L66-0',
               f'{abs(z):.5f}',f'{em:.5f}',*[f'{x*abs(ref):.5f}' for x in mag],f'{ang(z):.2f}',f'{ep:.2f}',
               *[f'{x+ang(ref):.2f}' for x in phase],f'{ref.real:.7f}',f'{ref.imag:.7f}',f'{abs(ref):.5f}',
               f'{ang(ref):.2f}',f'{abs(base):.4f}',f'{ang(base):.2f}']

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames',nargs='?',type=Path,const=ROOT/'overtone_fits/calibration/work/data')
    parser.add_argument('--save-fits',type=Path,help='Save complex fit samples when using --frames')
    parser.add_argument('--output',type=Path,default=ROOT/'generated/nr/paper_table.csv')
    parser.add_argument('--check',action='store_true',help='Compare every output byte with the distributed quoted table')
    parser.add_argument('--manuscript-bytes',action='store_true',help='Use the line endings and SHA-256 of the original figure input')
    a=parser.parse_args()
    if a.frames is None:
        if a.save_fits:parser.error('--save-fits requires --frames')
        with (HERE/'quoted_fits.csv').open(encoding='utf8') as f:table=list(summarize(csv.DictReader(f)))
    else:
        raw=list(measure(a.frames))
        if a.save_fits:save(a.save_fits,SAMPLES,raw)
        table=list(summarize(dict(zip(SAMPLES,r)) for r in raw))
    expected=HERE/'regression/figure_data/paper_table.csv'
    if a.output.resolve()==expected.resolve():parser.error('Choose an output path separate from the quoted reference table.')
    fmt=json.loads((HERE/'quoted_format.json').read_text(encoding='utf8')) if a.manuscript_bytes else {}
    save(a.output,HEADER,table,fmt.get('line_ending','\n'))
    if a.check:
        digest=fmt.get('sha256') or hashlib.sha256(expected.read_bytes()).hexdigest()
        if hashlib.sha256(a.output.read_bytes()).hexdigest()!=digest:raise ValueError('Rebuilt CSV differs from the quoted table')
    print(f'{len(table)} rows of the quoted estimator. Equal-spin ratios: '+', '.join(f"{float(r[-2]):.3f}" for r in table if r[0][-4:] in ('0001','0002','0003','0004'))+'.')
    if a.check:print('The generated CSV matches the quoted table byte for byte.')
if __name__=='__main__':main()

