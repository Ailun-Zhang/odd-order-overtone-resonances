"""Compare the two lateral continuations and the independently evaluated on-shell contour response."""
import argparse
import csv
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
HEADER=['chi','production_native_re','production_native_im','half_jump_re','half_jump_im','mean_re','mean_im',
        'half_jump_abs','half_jump_relative','lateral_separation_relative','pole_native_re','pole_native_im',
        'pole_minus_production_abs','pole_minus_production_relative','pole_minus_mean_relative','native','lip','pole']
def channel_sum(path):
    rec=json.loads(path.read_text(encoding='utf8'))
    return sum((1 if k[0]==k[1] else 2)*complex(*v[2]) for k,v in rec['channels'].items())

def values():
    def rows(p):
        with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
    pdir=HERE.parent/'pole_background'
    selected={float(r['chi']):r['record'] for r in rows(pdir/'selected.csv')}
    for row in rows(HERE/'adopted.csv'):
        if not row['native'] or not row['lip']:continue
        spin=float(row['chi']);pname=selected.get(spin,'')
        n=channel_sum(HERE/'records'/row['native'])
        h=channel_sum(HERE/'records'/row['lip'])/2
        mean=n+h;den=abs(mean)
        pvals=['']*5
        if pname:
            pole=complex(*json.loads((pdir/'records'/pname).read_text(encoding='utf8'))['Z_W3_native'][0])
            pvals=[pole.real,pole.imag,abs(pole-n),abs(pole-n)/den,abs(pole-mean)/den]
        yield [spin,n.real,n.imag,h.real,h.imag,mean.real,mean.imag,abs(h),abs(h)/den,2*abs(h)/den,*pvals,row['native'],row['lip'],pname]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--csv',action='store_true');p.add_argument('--spin',type=float)
    a=p.parse_args();rows=[r for r in values() if a.spin is None or abs(r[0]-a.spin)<1e-10]
    if not rows:p.error('No production lateral pair at this spin.')
    if a.csv:
        w=csv.writer(sys.stdout,lineterminator='\n');w.writerow(HEADER);w.writerows(rows);return
    print('spin | half jump / |z| | full lateral separation / |z| | pole – production native / |z| | pole – mean / |z|')
    for r in rows:
        print(' | '.join([f'{r[0]:g}',f'{r[8]:.8g}',f'{r[9]:.8g}',*[f'{x:.8g}' if x!='' else 'unavailable' for x in (r[13],r[14])]]))
if __name__=='__main__':main()

