"""Live numerical readouts from the compact coupling, frequency and contour records."""
import csv
import math
from pathlib import Path
from .pole_background.pole_table import records as pole_records, values as pole_values

def rows(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))

def lines(root,key):
    conf=rows(root/'table_data'/(key+'_rows.csv'))
    if key=='pole':
        p=pole_records()
        yield 'chi | Re pole | Im pole | Re background | Im background | |pole/z_native| | |rho| | arg(rho) [deg]'
        for r in conf:
            c=float(r['chi'])
            if c not in p:yield f'{c:g} | contour record pending';continue
            yield ' | '.join(f'{v:.12g}' for v in pole_values(p[c]))
    elif key=='kerrz':
        ztab={float(r['chi']):r for r in rows(root/'couplings/mixed.csv')}
        wtab={float(r['chi']):r for r in rows(root/'couplings/pair_frequencies.csv')}
        yield 'chi | z | |z/z_ref| | relative difference of reduced strain | 1000 K | 1000 |K|'
        for r in conf:
            c=float(r['chi']);m=ztab[c];f=wtab[c]
            z=complex(float(m['z_re']),float(m['z_im']))
            w0=complex(float(f['w0_real']),float(f['w0_imag']))
            w1=complex(float(f['w1_real']),float(f['w1_imag']))
            K=-1000j*(2*w0-w0.conjugate()-w1)*z
            yield f"{c:g} | {z:.10g} | {r['ratio'] or '—'} | {r['difference'] or '—'} | {K:.10g} | {abs(K):.10g}"
    elif key=='kerracc':
        a={float(r['chi']):r for r in rows(root/'third_order_kerr/resolution/adopted.csv')}
        ladder=rows(root/'third_order_kerr/resolution/ladder.csv')
        yield 'spin | assigned complex error | basis | adopted neutral grid | change of horizon fill'
        for r in conf:
            c=float(r['chi']);item=a[c]
            sel=next((x for x in ladder if x['native']==item['native'] and x['lip']==item['lip']),None)
            grid='pending';delta='unavailable'
            if sel:
                same=('chi','neutral_radial','neutral_angular','harmonic_radial','harmonic_angular','ell_max','cubic_radial','cubic_angular','lip','least_squares')
                alt=next((x for x in ladder if x['fill']!=sel['fill'] and all(x[k]==sel[k] for k in same)),None)
                grid=sel['neutral_radial']+' × '+sel['neutral_angular']
                if alt:delta=f"{abs(complex(float(alt['real'])-float(sel['real']),float(alt['imag'])-float(sel['imag']))):.5g}"
            yield f"{c:g} | {float(item['error']):.8g} | {r['basis']} | {grid} | {delta}"
