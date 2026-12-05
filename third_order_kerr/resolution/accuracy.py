"""Compare adjacent numerical grids and horizon fills at fixed remaining settings."""
import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
AXES={'neutral radial':('neutral_radial',),'neutral angular':('neutral_angular',),
      'harmonic metric':('harmonic_radial','harmonic_angular'),'curvature truncation':('ell_max',),
      'cubic grid':('cubic_radial','cubic_angular'),'horizon fill':('fill','fill_lower'),
      'contour angle':('contour_deg',),'neutral inner edge':('neutral_edge',)}
def comparisons():
    with (HERE/'ladder.csv').open(encoding='utf8',newline='') as f:
        native={}
        for r in csv.DictReader(f):
            if r['native'] not in native or int(r['lip_radial'])>int(native[r['native']]['lip_radial']):native[r['native']]=r
    dims=[c for cols in AXES.values() for c in cols]
    for variable,changed in AXES.items():
        groups=defaultdict(list)
        for r in native.values():
            if any(not r[k] for k in changed):continue
            groups[(r['chi'],*(r[k] for k in dims if k not in changed))].append(r)
        for group,rows in groups.items():
            def setting(r):
                return tuple(r[k] if k=='fill' else float(r[k]) for k in changed)
            rows.sort(key=setting)
            for lo,hi in zip(rows,rows[1:]):
                if setting(lo)==setting(hi):continue
                z=lambda v:complex(float(v['real']),float(v['imag']))
                yield [group[0],variable,'x'.join(lo[k] for k in changed),'x'.join(hi[k] for k in changed),
                       abs(z(hi)-z(lo)),lo['native'],hi['native']]

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spin',type=float)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    import sys
    f=args.output.open('w',encoding='utf8',newline='') if args.output else sys.stdout
    try:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('chi variation from_setting to_setting absolute_change lower_record upper_record'.split())
        w.writerows(r for r in comparisons() if args.spin is None or float(r[0])==args.spin)
    finally:
        if args.output:f.close()
