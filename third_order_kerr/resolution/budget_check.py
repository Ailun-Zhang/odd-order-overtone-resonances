"""Read the numerical basis of each mixed-coupling error in Table S25 from the released records."""
import argparse
import csv
import io
from decimal import Decimal,ROUND_HALF_UP
import itertools
import json
import math
import re
from pathlib import Path
from scipy.optimize import brentq
from native_response import channel_sum

HERE=Path(__file__).resolve().parent
TERMS='resolution source polar truncation harmonic_metric contour edge'.split()
def rows(name):
    with (HERE/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
def value(r):return complex(float(r['real']),float(r['imag']))
def dist(native,lip):return channel_sum(HERE/'records'/native)+channel_sum(HERE/'records'/lip)/2

def check_scans():
    scans=rows('horizon_scan.csv');trans=rows('scan_readout.csv');keys=set()
    for r in scans:
        key=tuple(r[k] for k in ('chi','neutral_edge','neutral_radial','neutral_angular','ell_max','fill_lower','degree','auxiliary_points','fit_upper'))
        if key in keys:raise ValueError(f'Duplicate horizon-source settings {key}')
        keys.add(key)
        if r['native']:
            rec=json.loads((HERE/'records'/r['native']).read_text(encoding='utf8'));f=rec['fill']
            tag=rec['tag0'];edge=tag.split('_lip-88_u')[-1].split('s')[0]
            if not math.isclose(int(edge)*.01,float(r['neutral_edge'])):raise ValueError('Inner edge disagrees with the native metric tag')
            for field,k in [('fill_lower','ULO'),('fit_upper','UHI'),('degree','ndeg'),('auxiliary_points','naux')]:
                if float(r[field])!=float(f[k]):raise ValueError(f'Extrapolation parameter {field} differs in {r["native"]}')
            if r['lip'] and abs(value(r)-dist(r['native'],r['lip']))>2e-13:raise ValueError('Source scan differs from its own native/lip pair')
        else:
            s=trans[int(r['source_record'].split('#L')[1])-2]
            if any(s[k]!=r[k] for k in ('chi','degree','fit_upper','fill_lower')) or value(s)!=value(r):
                raise ValueError('Reported source scan differs from its archived line')
            points={float(m[1]):complex(float(m[2]),float(m[3])) for m in re.finditer(
                r'(?:\bULO|\|)\s*(0\.\d+)\s*:?\s+([+-]?\d+\.\d+)([+-]\d+\.\d+)i',s['reported_line'])}
            if points.get(float(r['fill_lower']))!=value(r):raise ValueError('Archived source line and table differ')
    return scans

def rebuild_budget(destination=None):
    groups={}
    for r in rows('budget_grids.csv'):
        c=float(r['chi']);g=json.loads((HERE/'records'/r['native']).read_text(encoding='utf8'))
        m=re.search(r'_N(\d+)_(\d+)_lip',g['tag0'])
        if float(g['chi'])!=c or not m or m.groups()!=(r['neutral_radial'],r['neutral_angular']):
            raise ValueError('Table grid coordinates differ from the neutral metric')
        groups.setdefault(c,[]).append(int(m[1]))
    terms={(float(r['chi']),r['term']):float(r['listed']) for r in rows('budget_witnesses.csv')}
    errors={float(r['chi']):float(r['error']) for r in rows('adopted.csv')}
    buf=io.StringIO();w=csv.writer(buf,lineterminator='\n')
    w.writerow(['chi','levels','radial_grids',*TERMS,'assigned_error','quadrature','quadrature_one_digit','passes'])
    def one(x):
        d=Decimal(str(x))
        return float(d.quantize(Decimal(1).scaleb(d.adjusted()),rounding=ROUND_HALF_UP)) if x else 0.
    for c,g in groups.items():
        if len(g)!=len(set(g)):raise ValueError('Duplicated radial level')
        changes=[terms.get((c,t),'') for t in TERMS]
        rss=math.sqrt(sum(v*v for v in changes if v!=''))
        w.writerow([c,len(g),' '.join(map(str,sorted(g))),*changes,errors[c],rss,one(rss),int(one(errors[c])>=one(rss))])
    generated=buf.getvalue().encode('utf8')
    if generated!=(HERE/'error_budget.csv').read_bytes():raise ValueError('Rebuilt error budget differs from error_budget.csv')
    if destination:
        if destination.resolve()==(HERE/'error_budget.csv').resolve():raise ValueError('Use a separate output file')
        destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(generated)
def other_variations(ladder,scans,ad):
    """Fixed-setting alternatives and uncertainty scales independent of the assigned ledger."""
    out=[]
    by={}
    for r in ladder:
        k=r['native']
        if k not in by or (int(r['adopted']),int(r['lip_radial']))>(int(by[k]['adopted']),int(by[k]['lip_radial'])):by[k]=r
    for r in rows('differences.csv'):
        c=float(r['chi']);a,b=(by[r[k]] for k in ('lower_record','upper_record'))
        if c not in (.985,.99) or a['ell_max']!='12' and r['variation']!='curvature truncation':continue
        if a['neutral_angular']!='24' or a['fill']!='D' or a['neutral_edge']!='0.02' or float(a['contour_deg'])!=-50:continue
        kind=r['variation']
        wanted=(kind=='curvature truncation' and c==.985 and a['neutral_radial'] in ('144','168') or
                kind=='neutral radial' and (c,r['from_setting'],r['to_setting']) in ((.985,'168','192'),(.99,'196','224')) or
                kind=='harmonic metric' and c==.985 and a['neutral_radial']=='192')
        if not wanted:continue
        measured=abs(dist(a['native'],a['lip'])-dist(b['native'],b['lip']))
        if abs(measured-float(r['absolute_change']))>2e-13:raise ValueError('Fixed-setting difference disagrees with its JSON operands')
        out.append([c,kind,'neutral '+a['neutral_radial']+'x'+a['neutral_angular']+', cubic '+a['cubic_radial']+'x'+a['cubic_angular'],measured,a['native'],b['native']])
    ss={float(r['fill_lower']):r for r in scans if float(r['chi'])==.99 and r['neutral_edge']=='0.02' and r['degree']=='12'}
    if ss:
        a,b=ss[.06],ss[.08]
        out.append([.99,'wider source step','degree 12, cut 0.06 to 0.08',abs(value(a)-value(b)),a['source_record'],b['source_record']])
        ref=ad[.99]
        out.append([.99,'source degree','degree 12 versus production fill D at cut 0.06',abs(value(a)-dist(ref['native'],ref['lip'])),a['source_record'],ref['native']])
    green=HERE.parents[1]/'third_order_schwarzschild/bondi/data/papers/green_overlap.csv'
    if green.is_file():
        with green.open(encoding='utf8') as f:full=list(csv.DictReader(f))
        best={}
        for r in full:
            k=(r['tag'],r['method'])
            if k not in best or float(r['ode_rtol'])<float(best[k]['ode_rtol']):best[k]=r
        z=lambda r:complex(float(r['z_re']),float(r['z_im']))
        for kind,same in [('Green angular spread',lambda a,b:a[1]==b[1]),('Green representation difference',lambda a,b:a[0]==b[0])]:
            diff,ka,kb=max((abs(z(best[a])-z(best[b])),a,b) for a,b in itertools.combinations(best,2) if same(a,b))
            out.append([0.,kind,'finest tolerances; assigned error '+ad[0.]['error'],diff,' '.join(ka),' '.join(kb)])
    return out
def verify(out_path=None,rebuild_path=None,alternatives_path=None):
    rebuild_budget(rebuild_path)
    ladder=rows('ladder.csv');scans=check_scans()
    budget=rows('error_budget.csv');witness=rows('budget_witnesses.csv')
    listed={(float(r['chi']),r['term']):r for r in witness}
    relations={(float(r['chi']),r['term']):r for r in rows('budget_relations.csv')}
    grid={r['native']:r for r in ladder}
    ad={float(r['chi']):r for r in rows('adopted.csv')}
    notes=[]
    def summary(c,term,estimate,measured,rule,files):
        notes.append([c,term,estimate,'' if measured is None else measured,rule,files])
    for b in budget:
        c=float(b['chi']);limits=[]
        if not math.isclose(float(ad[c]['error']),float(b['assigned_error']),rel_tol=1e-14):
            raise ValueError(f'Assigned uncertainty differs from the adoption at spin {c}')
        for term in TERMS:
            if not b[term]:
                if (c,term) in relations:raise ValueError(f'Missing {c} {term}')
                continue
            w=listed[c,term];rel=relations[c,term];quoted=float(b[term]);limits.append(quoted)
            if Decimal(b[term])!=Decimal(w['listed']):raise ValueError(f'{c} {term} differs from its assigned entry')
            a,l,bn,bl=[w[k] for k in ('test_native','test_lip','reference_native','reference_lip')]
            files=' | '.join(v for v in (a,l,bn,bl) if v)
            obs=abs(dist(a,l)-dist(bn,bl)) if a and bn else None
            if obs is not None and abs(obs-float(w['measured_distance']))>2e-13:
                raise ValueError(f'{c} {term} disagrees with its component solves')
            rule=w['method'];exempt=False
            if term=='resolution' and c in (.8,.9):
                levels=list(map(int,b['radial_grids'].split()));top=grid[a];second=grid[bn]
                first=[r for r in ladder if float(r['chi'])==c and int(r['neutral_radial'])==levels[0] and r['fill']=='D'
                       and r['contour_deg']==top['contour_deg'] and r['neutral_edge']==top['neutral_edge']
                       and r['ell_max']==top['ell_max'] and r['harmonic_radial']==top['harmonic_radial']
                       and r['cubic_radial']==second['cubic_radial']]
                if not first:raise ValueError(f'Missing coarse grid at {c}')
                first=max(first,key=lambda r:(int(r['lip_radial']),int(r['neutral_angular'])))
                initial=dist(first['native'],first['lip'])
                ratio=abs(initial-dist(bn,bl))/obs
                x,y,z=levels
                exponent=brentq(lambda p:((y/x)**p-1)/(1-(y/z)**p)-ratio,.1,60)
                obs/=((z/y)**exponent-1);files+=' | '+first['native']+' | '+first['lip']
                rule=f'three-grid power-law extrapolation, exponent {exponent:.3f}'
            if term=='source' and c>=.985:
                ss=[r for r in scans if float(r['chi'])==c and float(r['neutral_edge'])==.02 and r['degree']=='12' and r['real']]
                selected={float(r['fill_lower']):r for r in ss}
                if c==.99:
                    points=[selected[x] for x in (.045,.06)]
                    obs=abs(value(points[1])-value(points[0]));rule='archived degree-12 plateau step, 0.045 to 0.060'
                else:
                    endpoints=(.045,.08,.12) if c==.985 else (.045,.06,.08,.12) if c==.9875 else (.06,.08,.12)
                    points=[selected[x] for x in endpoints]
                    dref=[r for r in ladder if float(r['chi'])==c and r['fill']=='D' and r['contour_deg']=='-50.0' and r['neutral_edge']=='0.02' and r['cubic_radial']=='60' and all(r[k]==points[0][k] for k in ('neutral_radial','neutral_angular','ell_max'))]
                    if not dref:raise ValueError(f'Missing production fill on scan at {c}')
                    ref=max(dref,key=lambda r:(int(r['adopted']),int(r['lip_radial']),-int(r['harmonic_radial'])))
                    obs=max(abs(value(s)-dist(ref['native'],ref['lip'])) for s in points)
                    rule='maximum sampled displacement from fill D on the scan grid'
                    files=ref['native']+' | '+ref['lip']
                    if c in (.9925,.995):
                        rule+='; source entry is an assigned envelope over the plateau';exempt=True
                        if obs>quoted:raise ValueError(f'Standard-edge plateau exceeds assigned envelope at {c}')
                files+=' | '+' | '.join(r['source_record'] for r in points)
            if rel['relation'] in ('<','≤'):
                if obs is None or obs>quoted+2e-13:raise ValueError(f'{c} {term} upper bound exceeded')
                rule+='; upper bound';exempt=True
            if obs is None:raise ValueError(f'{c} {term} lacks an identified source')
            if not exempt and abs(obs-quoted)>float(rel['printed_unit'])/2+2e-13:
                rule+='; stored assignment differs from rounding this operand pair'
            summary(c,term,quoted,obs,rule,files)
        rss=math.hypot(*limits)
        q=lambda x:float(f'{x:.1g}')
        if not math.isclose(rss,float(b['quadrature']),abs_tol=2e-15) or q(rss)!=float(b['quadrature_one_digit']) or q(rss)>q(float(b['assigned_error'])) or b['passes']!='1':
            raise ValueError(f'Quadrature rule fails at {c}')
        levels=list(map(int,b['radial_grids'].split()))
        if len(levels)!=int(b['levels']) or not set(levels)<=set(int(r['neutral_radial']) for r in ladder if float(r['chi'])==c):
            raise ValueError(f'Radial levels differ at {c}')
    if set(listed)!=set(relations):raise ValueError('Incomplete or extra uncertainty terms')
    alternatives=other_variations(ladder,scans,ad)
    if alternatives_path:
        alternatives_path.parent.mkdir(parents=True,exist_ok=True)
        with alternatives_path.open('w',encoding='utf8',newline='') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['chi','test','settings','absolute_change','first_input','second_input']);w.writerows(alternatives)
    if out_path:
        out_path.parent.mkdir(parents=True,exist_ok=True)
        with out_path.open('w',encoding='utf8',newline='') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['chi','term','assigned','from_records','definition','source_records']);w.writerows(notes)
    print(f'{len(budget)} uncertainty budgets, {len(notes)} listed components and {len(scans)} horizon-scan rows checked.')
    for c,t,q,v,rule,_ in notes:
        if 'differs from rounding' in rule:print(f'chi={c:g} {t}: tabulated {q:g}; direct comparison {v:.8g}.')
    # Diagnostic comparisons outside the budget, each printed with the reason it differs from the budget comparison.
    def sci(x):
        m,e=f'{x:.1e}'.split('e');return f'{m}e{int(e)}'
    reasons={(.985,'curvature truncation','neutral 168x24, cubic 60x20'):'The adopted value uses l_max = 12; this compares it with the l_max = 8 solution on the same grid',
             (0.,'Green angular spread'):'Spread between the finest contours of the radial Green-function evaluation'}
    step=next((v for c,t,q,v,_,_ in notes if c==.99 and t=='source' and v!=''),None)
    if step is not None:
        reasons[.99,'wider source step','degree 12, cut 0.06 to 0.08']='Outer step of a converging extrapolation sequence; the adopted cut 0.06 differs from 0.045 by '+sci(step)
    for c,kind,setting,change,_,_ in alternatives:
        why=reasons.get((c,kind,setting)) or reasons.get((c,kind))
        if why:print(f'Alternative comparison, not part of the budget: chi={c:g} {kind} ({setting.split(";")[0]}), {change:.8g}. {why}.')
    return notes
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path)
    p.add_argument('--alternatives',type=Path)
    a=p.parse_args();verify(a.output,alternatives_path=a.alternatives)

