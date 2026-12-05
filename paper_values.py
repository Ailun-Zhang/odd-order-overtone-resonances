"""Derived quantities used in the abstract, captions and running text. Frequencies use remnant-mass units."""
import argparse
import cmath
import csv
import math
from pathlib import Path
from third_order_kerr.pole_background.pole_table import records
ROOT=Path(__file__).resolve().parent
def rows(file):
    with (ROOT/file).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def kerr_values():
    w={float(r['chi']):r for r in rows('couplings/pair_frequencies.csv')}
    pole=records();out={}
    for r in rows('couplings/mixed.csv'):
        c=float(r['chi']);q=w[c]
        z=complex(float(r['z_re']),float(r['z_im']));w0=complex(float(q['w0_real']),float(q['w0_imag']));w1=complex(float(q['w1_real']),float(q['w1_imag']))
        delta=2*w0-w0.conjugate()-w1;eps=math.sqrt(1-c*c);kap=eps/(2*(1+eps));K=-1j*delta*z
        d=dict(z=z,delta=delta,eps=eps,kappa=kap,K=K,c1=eps*K/kap)
        if c in pole:
            p=pole[c];r1=complex(*p['R'][0]);r0=complex(*p['overtones']['0']['R'])
            zn=complex(*p['Z_W3_native'][0]);dp=complex(*p['Delta']);rho=(r1/r0)*kap/dp
            d.update(native=zn,rho=rho,pole=r1/dp,regular=complex(*p['Zreg_W3'][0]),pole_fraction=abs(r1/dp/zn),gap=abs(rho+1j),native_difference=abs(zn/z-1))
        out[c]=d
    return out
def kerr():
    a=kerr_values();low=[abs(r['K']) for c,r in a.items() if c<=.8]
    print("chi | |z| | |K| | epsilon K/kappa | |epsilon K/kappa| | |rho+i| | |R1/Delta|/|Z(Omega)| | contour native versus published mean, relative")
    for c,r in a.items():
        print(f"{c:g} | {abs(r['z']):.10g} | {abs(r['K']):.10g} | {r['c1']:.10g} | {abs(r['c1']):.10g} | "+
              (' | '.join(f'{r[k]:.9g}' for k in ('gap','pole_fraction','native_difference')) if 'rho' in r else '— | — | —'))
    print(f"Drive, zero through spin 0.8: {min(low):.8g} to {max(low):.8g}.")
    print(f"Coupling growth, 0 to 0.8: {abs(a[.8]['z']/a[0]['z']):.5g}; drive decrease, 0.8 to 0.99: {abs(a[.8]['K']/a[.99]['K']):.5g}.")
    high=[r['c1'] for c,r in a.items() if .9875<=c<=.995]
    center=sum(high)/len(high)
    print(f"High-spin |c1| range {min(map(abs,high)):.8g} to {max(map(abs,high)):.8g}; mean complex c1 {center:.8g}; modulus / 0.0057 = {abs(center)/.0057:.6g}.")
    for c,p in sorted(records().items()):
        print(f"chi={c:g} rho={a[c]['rho']:.8g} |rho|={abs(a[c]['rho']):.8g} phase={math.degrees(cmath.phase(a[c]['rho'])):.5f} deg; fundamental part={complex(*p['overtones']['0']['part']):.7g}, overtone part={a[c]['pole']:.7g}")
def lisa():
    population=rows('lisa/rates.csv');heavy=[];light=[]
    for r in population:
        seed='light' if r['model'].lower().startswith(('ls','popiii')) else 'heavy'
        v=(float(r['harmonic_per_year']),float(r['cubic_per_year']))
        (light if seed=='light' else heavy).append(v)
        print(f"{r['model']} ({seed} seeds), harmonic/year {v[0]:.6g}, cubic coefficient/year {v[1]:.6g}, expected in four years {4*v[1]:.5g}")
    print(f"Heavy seeds: harmonic {min(x for x,y in heavy):.6g} to {max(x for x,y in heavy):.6g}/year; cubic {min(y for x,y in heavy):.6g} to {max(y for x,y in heavy):.6g}/year.")
    print(f"Light seeds: harmonic {10*min(x for x,y in light):.6g} to {10*max(x for x,y in light):.6g} per decade.")
    print(f"Four-year heavy-seed expectation at three standard deviations: {4*min(y for x,y in heavy):.6g} to {4*max(y for x,y in heavy):.6g}.")
def spectrum():
    z=rows('pair_and_models/pair/data/qnm_22_tracks.csv')
    for r in rows('figures/qnm_66_study.csv'):
        if (r['l'],r['m'],r['n'])!=('6','6','1'):continue
        c=float(r['chi']);v=next((x for x in z if abs(float(x['chi'])-c)<1e-10 and x['n']=='0'),None)
        if v:w0=complex(float(v['omega_re']),float(v['omega_im']))
        else:
            from couplings._leaver import solve
            near=min((x for x in z if x['n']=='0'),key=lambda x:abs(float(x['chi'])-c))
            w0,_=solve(2,2,0,c,complex(float(near['omega_re']),float(near['omega_im'])),N=4000)
        w=complex(float(r['omega_re']),float(r['omega_im']))
        print(f'chi={c:g}: 3 omega220 relative to 661, complex distance {abs(3*w0-w)/-w.imag:.7f}; real offset {(3*w0-w).real/-w.imag:.7f} linewidths.')
    for r in rows('spectrum/ladder/data/eikonal_comparison.csv'):
        if r['ell'] not in ('2','3','4','32'):continue
        d=float(r['exact_gap_over_gamma1']);est=float(r['wkb_gap_over_wkb_gamma1'])
        if float(r['chi'])==.7:print(f"chi=.7 ell={r['ell']} exact {d:.8g} action {est:.8g} relative error {abs(est/d-1):.6%}")

def nr():
    table=rows('nr_product_test/regression/figure_data/paper_table.csv')
    eq=[r for r in table if r['simulation'][-4:] in ('0001','0002','0003','0004')]
    ratios=[float(r['final_over_theory']) for r in eq]
    angles=[float(r['final_minus_theory_arg_deg']) for r in eq]
    import statistics
    print(f'Equal-spin simulations: ratios {min(ratios):.6g} to {max(ratios):.6g}; mean {statistics.mean(ratios):.6g}; scatter {statistics.pstdev(ratios):.6g} (population) or {statistics.stdev(ratios):.6g} (sample); phases {min(angles):.4g} to {max(angles):.4g} degrees.')
    eq.sort(key=lambda r:float(r['chi_f']))
    for k in ('theory_abs','final_abs_Z66'):print(f'{k} fall across spins: {1-float(eq[-1][k])/float(eq[0][k]):.5%}')
    for r in rows('nr_product_test/residuals.csv'):
        print(f"start {r['start']}: no cubic / Kerr = {float(r['no_cubic'])/float(r['kerr']):.5g}, Schwarzschild / Kerr = {float(r['schwarzschild'])/float(r['kerr']):.5g}")
    for r in rows('nr_product_test/regression/figure_data/rivals.csv'):
        if r['sim']=='0001' and ('inspiral' in r['quantity'] or '-30 M' in r['quantity']):
            print(r['quantity'],r['abs'],r['arg_deg'])
if __name__=='__main__':
    topics={'kerr':kerr,'lisa':lisa,'nr':nr,'spectrum':spectrum}
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('topic',choices=topics)
    topics[p.parse_args().topic]()
