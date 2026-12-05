"""Record-level quantities for comparisons between Kerr solvers, strain fits and table conventions."""
import csv
import json
from pathlib import Path
import numpy as np
from third_order_kerr.resolution.native_response import HEADER,values
ROOT=Path(__file__).resolve().parents[1]
def rows(path,delimiter=','):
    with (ROOT/path).open(encoding='utf8') as f:return list(csv.DictReader(f,delimiter=delimiter))
def calculate(add):
    pairs=[dict(zip(HEADER,r)) for r in values()]
    for r in pairs:
        c=r['chi']
        for k in ('half_jump_relative','lateral_separation_relative','pole_minus_production_relative','pole_minus_mean_relative'):
            if r[k]!='':add(f'K{c:g}',k,r[k],k.replace('_',' ')+' using adopted production fields')
    high=[r for r in pairs if r['chi']>=.95]
    add('continuations','max_half_jump',max(r['half_jump_relative'] for r in high),'maximum |half lip jump| / |production mean| from spin 0.95')
    table=rows('nr_product_test/regression/figure_data/paper_table.csv')
    ref=next(r for r in table if r['simulation'].endswith(':0305'));c=float(ref['chi_f'])
    add('calibration','spin',c,'remnant spin of SXS:BBH:0305')
    r=next(r for r in rows('couplings/mixed.csv') if float(r['chi'])==c)
    add('calibration','mixed_error',r['z_err'],'absolute uncertainty of the benchmark mixed coupling')
    eq=[r for r in table if r['simulation'][-4:] in ('0001','0002','0003','0004')]
    phase=[(float(r['final_arg_hi68'])-float(r['final_arg_lo68']))/2 for r in eq]
    for k,v in [('phase_half_min',min(phase)),('phase_half_max',max(phase)),
                ('phase_center',np.mean([float(r['final_minus_theory_arg_deg']) for r in eq]))]:
        add('NR',k,v,'equal-spin quoted fits: phase offset or half-width of the 16–84 percentile interval in degrees')
    r=next(r for r in rows('third_order_schwarzschild/bondi/data/contributions.csv') if r['role']=='total')
    for col in ('re','im'):
        add('bondi','separate_'+col,r['assigned_strain_'+col],'separately solved Bondi strain, '+col+' component')
    zero=next(r for r in rows('text_checks/gravity_controls.tsv','\t') if r['quantity']=='zero_spin')
    kerr,bondi=[complex(x.strip().replace('i','j')) for x in zero['values'].split(';')[:2]]
    add('bondi','kerr_relative',abs(kerr/bondi-1),'independent zero-spin Kerr and Bondi strain comparison')
    a=next(r for r in rows('couplings/same_sign.csv') if r['channel']=='Z66_000' and float(r['chi'])==0)
    b=rows('third_order_schwarzschild/radial/data/cubic_same_sign_validation.csv')[0]
    add('same_sign','zero_relative',abs(complex(float(a['real']),float(a['imag']))/complex(float(b['ref_re']),float(b['ref_im']))-1),
        'relative distance of the zero-spin Kerr cubic to the Schwarzschild reference')
    other=[float(r['absolute_error']) for r in rows('couplings/same_sign.csv') if r['channel']=='Z66_000' and float(r['chi']) not in (0,.692085)]
    add('same_sign','other_error_min',min(other),'minimum assigned Z66 numerical error across the other measured spins')
    add('same_sign','other_error_max',max(other),'maximum assigned Z66 numerical error across the other measured spins')

