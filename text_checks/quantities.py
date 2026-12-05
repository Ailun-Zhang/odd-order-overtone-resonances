"""Independent numerical witnesses for claims in the running text; all inputs are in this checkout."""
import argparse,csv,math,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from paper_values import kerr_values,rows
from third_order_kerr.pole_background.pole_table import records

def calculate():
    a=kerr_values();out=[];poles=records()
    def add(k,tag,y,note):out.append([k,tag,float(y),note])
    for c,r in a.items():
        k=f'K{c:g}';e=r['eps'];z=r['z'];K=r['K'];q=r['c1']
        for label,val,expr in [('z',abs(z),'|z|'),('real_z',z.real,'Re z'),('imag_z',z.imag,'Im z'),
                ('drive',abs(K),'|−i Δ z|'),('c1_re',q.real,'Re(ε K/κ)'),('c1_im',q.imag,'Im(ε K/κ)'),('c1_abs',abs(q),'|ε K/κ|'),('epsilon',e,'sqrt(1−χ²)')]:
            add(k,label,val,expr)
        if 'rho' in r:
            p=poles[c]
            for lab,val,formula in [('rho_abs',abs(r['rho']),'|(R1/R0) κ/Δ|'),('rho_arg',math.degrees(__import__('cmath').phase(r['rho'])),'arg rho (degrees)'),
                  ('rho_distance',r['gap'],'|rho+i|'),('pole_ratio',r['pole_fraction'],'|R1/Δ|/|Z(Ω)|'),
                  ('native_diff',r['native_difference'],'independent contour native versus published mean, |Z(Ω)/z−1|'),('n0_re',p['overtones']['0']['part'][0],'Re fundamental modal part'),
                  ('n0_im',p['overtones']['0']['part'][1],'Im fundamental modal part'),('n1_re',r['pole'].real,'Re first-overtone modal part'),('n1_im',r['pole'].imag,'Im first-overtone modal part'),
                  ('native_re',r['native'].real,'Re Z(Ω)'),('native_im',r['native'].imag,'Im Z(Ω)')]:
                add(k,lab,val,formula)
            for j,v in enumerate(p.get('bands',{}).get('R',[])):add(k,'radial_band'+str(j),abs(complex(*v)/complex(*p['R'][0])),'|band contribution/R1|')
            if 'fixedT' in p:add(k,'continuation_ratio',abs(complex(*p['fixedT']['R'][0])/complex(*p['R'][0])),'|R1 at fixed physical source / R1 at fixed factored source|')
    # The paper integrates to exact band boundaries. The contour JSON also contains
    # a distinct partition by collocation node. Both diagnostics are kept.
    sys.path.insert(0,str(ROOT/'third_order_kerr/pole_background'))
    from radial_bands import band_values
    for j,v in enumerate(band_values(.99)[1]):add('K0.99',f'continuous_band{j}',v,'continuous Green integral; modulus of band integral / modulus of total')
    low=[abs(r['K']) for c,r in a.items() if c<=.8]
    hi=[r['c1'] for c,r in a.items() if .9875<=c<=.995]
    add('drive','low_min',min(low),'minimum |K| at χ≤0.8');add('drive','low_max',max(low),'maximum |K| at χ≤0.8')
    add('drive','fall',abs(a[.8]['K']/a[.99]['K']),'|K(0.8)/K(0.99)|');add('drive','growth',abs(a[.8]['z']/a[0]['z']),'|z(0.8)/z(0)|')
    rr=[r['pole_fraction'] for c,r in a.items() if .3<=c<=.9 and 'rho' in r]
    add('drive','maximum_spin',max((c for c in a if c<=.8),key=lambda c:abs(a[c]['K'])),'spin maximizing the drive up to 0.8')
    add('pole','relative_minimum_spin',min((c for c in a if 'rho' in a[c]),key=lambda c:a[c]['gap']),'spin minimizing |rho+i|')
    add('pole','low_min',min(rr),'smallest pole fraction χ=0.3 to 0.9');add('pole','low_max',max(rr),'largest pole fraction χ=0.3 to 0.9')
    add('pole','high_native_max',max(r['native_difference'] for c,r in a.items() if c>=.95 and 'rho' in r),'maximum independent contour-native versus published mean difference at measured χ≥0.95')
    avg=sum(hi)/len(hi)
    for lab,y in [('min',min(map(abs,hi))),('max',max(map(abs,hi))),('mean_re',avg.real),('mean_im',avg.imag),('to_flux',abs(avg)/.0057)]:
        add('surviving',lab,y,'εK/κ over χ=0.9875 to 0.995; flux comparison uses 0.0057')
    pops=rows('lisa/rates.csv')
    for heavy in (True,False):
        group='heavy' if heavy else 'light'
        pop=[r for r in pops if (r['model'].startswith(('HS','Q3')))==heavy]
        for col,lab in [('harmonic_per_year','harmonic'),('cubic_per_year','coefficient')]:
            vs=[float(r[col]) for r in pop]
            for n,t in [(1,'year'),(4,'mission'),(10,'decade')]:
                for op,x in [('min',min(vs)),('max',max(vs))]:add(group,f'{lab}_{t}_{op}',n*x,f'{op} {col} × {n} years')
    q=rows('nr_product_test/regression/figure_data/paper_table.csv')
    eq=sorted([r for r in q if r['simulation'][-4:] in ('0001','0002','0003','0004')],key=lambda r:float(r['chi_f']))
    ratio=[float(r['final_over_theory']) for r in eq];phase=[float(r['final_minus_theory_arg_deg']) for r in eq]
    for stat,v in [('min',min(ratio)),('max',max(ratio)),('mean',statistics.mean(ratio)),('scatter',100*statistics.stdev(ratio)),('min_angle',min(phase)),('max_angle',max(phase))]:
        add('NR',stat,v,'equally weighted four equal-spin simulations; sample standard deviation in percent')
    for v,lab in [('theory_abs','theory_fall'),('final_abs_Z66','measured_fall')]:add('NR',lab,100*(1-float(eq[-1][v])/float(eq[0][v])),'relative decrease over the spin series (%)')
    for r in rows('nr_product_test/residuals.csv'):
        add('NR',f"no_to_kerr_{r['start']}",float(r['no_cubic'])/float(r['kerr']),'unrounded rms ratio, start in initial masses')
        add('NR',f"schw_to_kerr_{r['start']}",float(r['schwarzschild'])/float(r['kerr']),'unrounded rms ratio, start in initial masses')
    for r in rows('text_checks/dominant_harmonic.csv'):
        if (int(r['N']),int(r['start_Mi'])) in ((2,0),(4,6),(7,10)):
            add('dominant',r['N']+'_'+r['start_Mi'],float(r['abs']),'modulus of free cubic coefficient, specified depth/start')
    phases=[float(r['phase_deg']) for r in rows('text_checks/dominant_harmonic.csv')]
    add('dominant','phase_span',max(abs((x-y+180)%360-180) for x in phases for y in phases),'largest circular phase separation in degrees')
    with (ROOT/'text_checks/fit_controls.tsv').open(encoding='utf8') as f:
        rec=next(r['record'] for r in csv.DictReader(f,delimiter='\t') if r['experiment']=='higher overtone sensitivity' and r['record'].startswith('== 0001'))
    import re
    amplitude=float(re.search(r'\bA0 ([\d.]+)@',rec)[1]);sim=next(r for r in q if r['simulation'].endswith('0001'))
    modes=rows('couplings/frequencies.csv');freq=min((r for r in modes if (r['ell'],r['m'],r['n'])==('2','2','0')),key=lambda r:abs(float(r['chi'])-float(sim['chi_f'])))
    for t in (8,20):
        add('NR','parent_power_'+str(t),amplitude**2*math.exp(2*float(freq['imag'])*t/float(sim['Mf_over_M'])),'measured fundamental power at start time in initial masses')
    for r in rows('third_order_kerr/resolution/controls.csv'):
        if r['fill']=='D':
            add(f"control{float(r['chi']):g}",r['variation']+'_'+r['edge']+'_'+r['neutral_radial'],r['absolute_shift'],'complex distance between test and reference grids')
    h=next(r for r in rows('spectrum/ladder/data/smooth_coefficients.csv') if r['ell']==r['m']=='2')
    add('ladder','smooth',4*float(h['H'])/3,'d/epsilon squared from four thirds of the smooth angular coefficient H')
    import mpmath as mp
    with mp.workdps(40):
        delta=mp.mpf(next(r['delta_re'] for r in rows('spectrum/continued_fractions/data/extremal_angular.csv') if r['l']==r['m']=='2'))
        C=mp.exp(-mp.pi*delta)/mp.gamma(2j*delta)
        for s in (-2,2):C*=mp.gamma(.5+s-1j*(2+delta))/mp.gamma(.5+s-1j*(2-delta))
        for tag,sgn in [('lower',-1),('upper',1)]:
            add('ladder','floor_'+tag,2*abs(C)*(mp.sqrt(1+4*delta**2)+sgn)/3,'reflection extrema from the gamma-function matching coefficient and the synchronous angular eigenvalue')
    zrows=[r for r in rows('couplings/mixed.csv') if float(r['chi'])<=.8 and r['red_re'] and r['red_im']]
    ratios=[abs(complex(float(r['z_re']),float(r['z_im']))/complex(float(r['red_re']),float(r['red_im']))) for r in zrows]
    for tag,val in [('min',min(ratios)),('max',max(ratios))]:
        add('drive','full_over_reduced_'+tag,val,'full over reduced coupling modulus at spins up to 0.8')
    spec=rows('spectrum/ladder/data/eikonal_comparison.csv')
    for label,w in [('min',min),('max',max)]:
        add('spectrum','damping_'+label,w(float(r['omega1_im'])/float(r['omega0_im']) for r in spec),'gamma1/gamma0 over Table S7 modes and spins')
    for r in spec:
        if float(r['chi'])==.7:
            d=float(r['exact_gap_over_gamma1']);est=float(r['wkb_gap_over_wkb_gamma1'])
            for lab,val in [('exact',d),('action',est),('percent_error',100*abs(est/d-1))]:
                add('eikonal',r['ell']+'_'+lab,val,'chi=0.7; exact distance and photon-orbit estimate')
    # Calibration convention from common.py and the independently tabulated frequency pair.
    import ast
    txt=(ROOT/'overtone_fits/calibration/work/common.py').read_text(encoding='utf8')
    v={x.targets[0].id:ast.literal_eval(x.value) for x in ast.parse(txt).body if isinstance(x,ast.Assign)
       and isinstance(x.targets[0],ast.Name) and x.targets[0].id in ('A0','BD')}
    chi=.692085;K=a[chi]['K']*abs(v['A0'])**2*v['A0'];C=a[chi]['z']*abs(v['A0'])**2*v['A0'];B=v['BD']-C
    w=next(r for r in rows('couplings/pair_frequencies.csv') if float(r['chi'])==chi);shift=1j*K/v['BD']
    for lab,x in [('fundamental',abs(C/v['A0'])),('split',abs(C/B)),('dressed',abs(C/v['BD'])),('real_shift',100*shift.real/float(w['w1_real'])),
                  ('damping_shift',100*shift.imag/float(w['w1_imag'])),('per_damping',100*abs(K/v['BD'])/-float(w['w1_imag']))]:
        add('calibration',lab,x,'SXS:BBH:0305, +3 initial masses')
    r=rows('nr_product_test/residuals.csv')
    for num,lab in [('no_cubic','without_cubic'),('schwarzschild','Schwarzschild')]:
        vals=[float(x[num])/float(x['kerr']) for x in r]
        for op,f in [('min',min),('max',max)]:add('residuals',lab+'_'+op,f(vals),'ratio of unrounded rms residuals')
    for r in rows('spectrum/ladder/data/detuning_vs_spin.csv'):
        if r['product']=='22_quintic_00000_to_2':add('quintic',f"chi{float(r['chi']):g}",float(r['d']),'three fundamentals and two conjugates to n=2')
    # A direct joint norm in the spherical strain includes both real and imaginary frequency offsets.
    track=rows('pair_and_models/pair/data/qnm_22_tracks.csv')
    chi=.7
    w22={int(r['n']):complex(float(r['omega_re']),float(r['omega_im'])) for r in track if abs(float(r['chi'])-chi)<1e-9}
    w44={}
    for n in range(4):
        data=rows(f'spectrum/continued_fractions/data/qnm_44{n}.csv')
        r=next(x for x in data if abs(float(x['chi'])-chi)<1e-9);w44[n]=complex(float(r['Re']),float(r['Im']))
    r=next(x for x in rows('figures/fig1_ladder_qnm66.csv') if x['l']=='4' and x['n']=='4')
    w44[4]=complex(float(r['omega_re']),float(r['omega_im']))
    cub=[abs(w22[a]+w22[b]-w22[j].conjugate()-w22[1+a+b+j])/-w22[1+a+b+j].imag for a,b in ((0,0),(0,1),(1,1)) for j in (0,1)]
    quad=[min(abs(w22[a]+w22[b]-v)/-v.imag for v in w44.values()) for a,b in ((0,0),(0,1),(1,1))]
    for tag,v in [('cubic_min',min(cub)),('cubic_max',max(cub)),('quadratic_min',min(quad)),('quadratic_00',quad[0])]:
        add('fig1',tag,v,'signed 220/221 products at chi=0.7 in target linewidths')
    for r in rows('figures/qnm_66_study.csv'):
        c=float(r['chi'])
        if (r['l'],r['n'])!=('6','1'):continue
        obs=next((x for x in track if x['n']=='0' and abs(float(x['chi'])-c)<1e-9),None)
        if obs:
            w0=complex(float(obs['omega_re']),float(obs['omega_im']));w=complex(float(r['omega_re']),float(r['omega_im']))
            add('spectrum',f'cube{c:g}',abs(3*w0-w)/-w.imag,'|3ω220−ω661|/γ661')
    from text_checks.review_values import calculate as review_values
    review_values(add)
    return out
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path)
    arg=parser.parse_args();f=arg.output.open('w',encoding='utf8',newline='') if arg.output else sys.stdout
    try:
        w=csv.writer(f,lineterminator='\n');w.writerow(['case','quantity','value','calculation']);w.writerows(calculate())
    finally:
        if arg.output:f.close()
