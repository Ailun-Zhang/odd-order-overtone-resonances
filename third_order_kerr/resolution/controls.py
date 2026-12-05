"""Paired changes of the complex coupling under contour-angle and neutral inner-edge variations."""
import csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
def rows():
    with (HERE/'ladder.csv').open(encoding='utf8',newline='') as f:data=list(csv.DictReader(f))
    # Keep the highest available lip resolution for each native source.
    mono={}
    for r in data:
        if r['fill'] not in ('D','E') or not r['neutral_edge']:continue
        key=(r['native'],r['contour_deg'],r['neutral_edge'])
        if key not in mono or int(r['lip_radial'])>int(mono[key]['lip_radial']):mono[key]=r
    full=list(mono.values())
    for r in sorted(full,key=lambda x:(float(x['chi']),float(x['contour_deg']),float(x['neutral_edge']),int(x['neutral_radial']),x['fill'])):
        angle=float(r['contour_deg']);edge=float(r['neutral_edge']);c=float(r['chi'])
        if (r['cubic_radial'],r['cubic_angular'])!=('60','20'):continue
        if angle!=-60 and not (c in (.99,.995) and edge in (.01,.03)):continue
        fixed=('chi','neutral_angular','harmonic_radial','harmonic_angular','ell_max','cubic_radial','cubic_angular','fill','fill_lower')
        controls=[x for x in full if float(x['contour_deg'])==-50 and float(x['neutral_edge'])==.02 and all(x[k]==r[k] for k in fixed)]
        nr=r['neutral_radial']
        # The finer inner-edge sequence at .99 is compared with the 196 x 24 reference.
        reference='196' if (c==.99 and nr=='280' and edge==.01) else nr
        controls=[x for x in controls if x['neutral_radial']==reference]
        if not controls:raise ValueError('Missing control reference for '+r['native'])
        z=lambda row:complex(float(row['real']),float(row['imag']))
        ref=max(controls,key=lambda x:(int(x['adopted']),int(x['lip_radial']),x['native']))
        special=(c==.995 and edge==.01 and nr=='288' and r['fill']=='D')
        pairs=[('angle' if angle==-60 else 'edge, equal cubic grid' if special else 'edge',ref)]
        if special:
            # The quoted 288-node reference is the refined cubic evaluation on those neutral fields.
            fine=next(x for x in full if x['cubic_radial']=='80' and x['cubic_angular']=='24'
                      and x['neutral_radial']==reference and float(x['neutral_edge'])==.02 and float(x['contour_deg'])==-50
                      and all(x[k]==r[k] for k in fixed if k not in ('cubic_radial','cubic_angular')))
            pairs.append(('edge',fine))
        for kind,ref in pairs:
            dz=z(r)-z(ref)
            yield [c,kind,r['fill'],angle,edge,nr,reference,z(r).real,z(r).imag,z(ref).real,z(ref).imag,dz.real,dz.imag,abs(dz),r['native'],r['lip'],ref['native'],ref['lip'],ref['cubic_radial'],ref['cubic_angular']]
HEADER='chi variation fill angle_deg edge neutral_radial reference_radial real imag reference_real reference_imag shift_re shift_im absolute_shift native lip reference_native reference_lip reference_cubic_radial reference_cubic_angular'.split()
if __name__=='__main__':
    import argparse,sys
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--all-fills',action='store_true');p.add_argument('--csv',action='store_true')
    args=p.parse_args()
    if args.csv:
        w=csv.writer(sys.stdout,lineterminator='\n');w.writerow(HEADER);w.writerows(rows())
    else:
        print('spin | test | fill | angle | inner edge | radial nodes (test / reference) | absolute change')
        for r in rows():
            if args.all_fills or r[2]=='D':print(f'{r[0]:g} | {r[1]} | {r[2]} | {r[3]:g} | {r[4]:g} | {r[5]} / {r[6]} | {r[13]:.8g}')
