"""Rerun the seven population integrals for the comparable-mass cut and compare with the released rates."""
import argparse,csv,os,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def run(directory,dest):
    with (ROOT/'lisa/rates.csv').open(encoding='utf8') as f:models=list(csv.DictReader(f))
    result=[];border=0
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
        p=Path(stage)/'rates.csv'
        env={**os.environ,'POPULATIONS_QNEAR':'1.5','POPULATIONS_NOQBOOST':'1','POPULATIONS_TSCALE':'1','POPULATIONS_RESULT':str(p.resolve())}
        for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):env[k]='1'
        for r in models:
            cat=directory/(r['model']+'.dat.bz2')
            if not cat.is_file():raise SystemExit(f'Missing {cat.name}. Run python fetch_data.py catalogs, or supply --catalog-dir with the original catalogues.')
            s=subprocess.run([sys.executable,'-B',str(ROOT/'lisa/populations/work/s6b_population.py'),str(cat),r['model']+'_Q15'],env=env,check=True,capture_output=True,text=True,encoding='utf8')
            with p.open(encoding='utf8') as f:line=list(csv.reader(f))[-1]
            vals=dict(v.split('=') for v in line[3:])
            values=[float(vals[k]) for k in ('n_all','a_q2','c3_q2')]
            ref=[float(r[k]) for k in ('mergers_per_year','harmonic_per_year','cubic_per_year')]
            if values!=ref:raise ValueError(f"Catalog reduction differs for {r['model']}: {values}, stored {ref}")
            border+=int(vals['boundary_events'])
            result.append([r['model'],*values,int(vals['boundary_events']),vals['boundary_harmonic'],vals['boundary_cubic']])
    with dest.open('w',encoding='utf8',newline='') as stream:
        w=csv.writer(stream,lineterminator='\n');w.writerow(['model','mergers_per_year','harmonic_per_year','cubic_per_year','events_at_cut','harmonic_rate_at_cut','cubic_rate_at_cut']);w.writerows(result)
    print(f'{len(result)} catalog reductions reproduced the three reported rate columns. Events exactly at the cut among eligible rows: {border}.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog-dir',type=Path,default=ROOT/'external_data/catalogs')
    p.add_argument('--output',type=Path,default=ROOT/'generated/lisa/checked_rates.csv');a=p.parse_args();run(a.catalog_dir,a.output)
