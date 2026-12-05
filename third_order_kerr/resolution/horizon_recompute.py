"""List or repeat the auxiliary source extrapolations on a regenerated metric case."""
import argparse,csv,json,os,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('chi',type=float);p.add_argument('--case',type=Path,help='A populated work/ and data/ case produced by run_resolution.py')
    p.add_argument('--run',action='store_true',help='Execute the cubic solves on the regenerated fields')
    a=p.parse_args()
    rows=lambda name:list(csv.DictReader((HERE/name).read_text(encoding='utf8').splitlines()))
    ad=next((r for r in rows('adopted.csv') if float(r['chi'])==a.chi),None)
    if not ad or not ad['native']:p.error('No adopted Kerr field pair for this spin.')
    for r in rows('horizon_scan.csv'):
        if float(r['chi'])!=a.chi:continue
        rec=json.loads((HERE/'records'/(r['native'] or ad['native'])).read_text(encoding='utf8'))
        settings={'MIXED_UCUT':r['fill_lower'],'MIXED_ULO':r['fill_lower'],'MIXED_UHI':r['fit_upper'],
                  'MIXED_NAUX':r['auxiliary_points'],'MIXED_DEG':r['degree'],'MIXED_SPEEDUPS':'1','MIXED_WORKERS':'1',
                  'MIXED_SUFFIX':f"_source_u{r['fill_lower']}_d{r['degree']}_n{r['auxiliary_points']}"}
        args=['third.py',str(a.chi),'0',str(int(rec['beta'])),str(rec['Nt3']),str(rec['nth3']),'8',rec['tag0'],rec['tag4']]
        print(json.dumps({'settings':settings,'command':args}))
        if a.run:
            if not a.case or not (a.case/'work/third.py').is_file():p.error('Supply --case with regenerated metric fields.')
            for tag in (rec['tag0'],rec['tag4']):
                if not (a.case/'data'/('X_'+tag+'.npy')).is_file():p.error('Regenerate the metric array for '+tag+' in the case data directory.')
            env={**os.environ,**settings}
            for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):env[k]='1'
            subprocess.run([sys.executable,'-B',*args],cwd=a.case/'work',env=env,check=True)
if __name__=='__main__':main()

