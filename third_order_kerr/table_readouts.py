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
        yield 'spin | levels | resolution | source | polar | curvature truncation | fourth harmonic | contour | edge | assigned | quadrature (one significant digit)'
        keys='chi levels resolution source polar truncation harmonic_metric contour edge assigned_error quadrature_one_digit'.split()
        signs={(r['chi'],r['term']):r['relation'] for r in rows(root/'third_order_kerr/resolution/budget_relations.csv')}
        for r in rows(root/'third_order_kerr/resolution/error_budget.csv'):
            yield ' | '.join((signs.get((r['chi'],k),'=').strip('=')+r[k]) if r[k] else '—' for k in keys)
