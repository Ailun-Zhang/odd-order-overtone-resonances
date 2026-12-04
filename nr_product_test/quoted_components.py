"""Reproduce the component magnitudes and residuals of the quoted model for SXS:BBH_ExtCCE:0001."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from couplings import _regression as model
from couplings.product_test import _Signal

def measure(frame):
    with np.load(frame,allow_pickle=False) as data:
        modes=data['modes']
        h={(l,m):modes[:,l*(l+1)+m] for l,m in ((2,2),(3,2),(3,3),(4,4),(5,4),(6,6))}
        s=_Signal(data['t'],h,float(data['mf']),float(data['chi']))
    s.edition='paper'
    y,tq,t3,q=model.setup(s)
    zk=model.paper_reference(s.chi)
    quad=s.h(6,6)-y+q*tq
    cols=[s.e((6,6,n)) for n in range(5)]+[s.e((7,6,0)),s.e((7,6,1)),s.one]
    rest=y-q*tq
    c=model.lsq(rest-zk*t3,s.mask(8),cols)[0]
    lin=sum(x*v for x,v in zip(c,cols))
    i=np.argmin(abs(s.t-10))
    values=[abs(v[i]) for v in (s.h(6,6),quad,zk*t3,lin)]
    result=[]
    for start in (6,8,10,12):
        mask=s.mask(start);row=[]
        for z in (0,model.paper_reference(0),zk,None):
            if z is None:_,rms=model.lsq(rest,mask,cols+[t3])
            else:_,rms=model.lsq(rest-z*t3,mask,cols)
            row.append(rms)
        result.append([start,*row])
    return [s.t[i],*values],result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frame',type=Path,help='Prepared primary remnant-frame NPZ')
    parser.add_argument('--output',type=Path,default=Path('generated/nr_components'))
    args=parser.parse_args()
    if not args.frame.is_file():parser.error("Supply the prepared primary remnant frame from the SXS acquisition and frame-preparation instructions.")
    comp,res=measure(args.frame)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,header,rows in [('components','time h66 quadratic cubic linear',[comp]),('residuals','start no_cubic schwarzschild kerr free',res)]:
        with (args.output/(name+'.csv')).open('w',encoding='utf8',newline='') as stream:
            writer=csv.writer(stream,lineterminator='\n');writer.writerow(header.split());writer.writerows(rows)
    print("Component magnitudes and root-mean-square residuals written.")
