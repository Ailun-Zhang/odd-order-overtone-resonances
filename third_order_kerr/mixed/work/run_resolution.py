"""Reproduce a Kerr resolution case. --plan lists the numerical programs and their inputs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

def stages(spin,nt4,nth4,wnt,wnl,nt,nth,top=False,env=None):
    env=os.environ if env is None else env
    def opt(k,d):return env.get('MIXED_'+k,str(d))
    beta=int(opt('BETA',-50));edge=float(opt('UCUT2M0',.02))
    tag=opt('TAG2M0','_u02s')
    if edge!=.02 and 'MIXED_TAG2M0' not in env:
        tag='_u'+format(edge,'g').split('.')[1].rjust(2,'0')+'s'
    c=f'{spin:.4f}'; l=opt('LMAXW',8); at=opt('NTHW',20)
    wtag=f'chi{c}_n00_bt{beta}_Nt{wnt}_Nl{wnl}_scri'
    mirror=wtag.replace(f'_bt{beta}_',f'_bt{-beta}_')
    f0=f'n6w_m0_n0_chi{c}_b{beta}_N{nt}_{nth}_lip-88{tag}'
    def fourth(n,a):return f'n6_m4_n0_chi{c}_b{beta}_N{n}_{a}_u02'
    f4=fourth(nt4,nth4);nb=int(opt('NT4B',nt4+8));ab=int(opt('NTH4B',nth4+4))
    settings={'MIXED_SPEEDUPS':'1','MIXED_LSDRIVER':opt('LSDRIVER','gelsy')}
    result=[]
    def add(program,args,**kw):
        result.append((program,list(map(str,args)),{**settings,**{'MIXED_'+k:str(v) for k,v in kw.items()}}))
    def fill(name):
        u,hi,n,d=(.06,.6,14,10) if name=='D' else (.03,.5,16,12)
        return dict(UCUT=u,ULO=u,UHI=hi,NAUX=n,DEG=d)
    add('parents_any.py',[spin,0])
    add('solve2.py',[spin,'m4',0,beta,nt4,nth4],UCUT2=.02,TAG2='_u02')
    if top:add('solve2.py',[spin,'m4',0,beta,nb,ab],UCUT2=.02,TAG2='_u02')
    add('weyl1d.py',[spin,'0,0',f'{beta},{-beta}',wnt,wnl,at,l,'88,-88'],MATCH='scri')
    for n in opt('JUMPS','80 100').split():add('third_delta.py',[spin,beta,n,at,l,wtag,l],ALPHA='scri',**fill('D'))
    add('solve2w.py',[spin,0,beta,nt,nth,wtag,mirror],UCUT2=edge,TAG2=tag)
    def cubic(n,a,ft,f,suffix):
        add('third.py',[spin,0,beta,n,a,opt('LMAX3',8),f0,ft],SUFFIX=suffix,**fill(f))
    for f in 'DE':cubic(opt('NT3',60),opt('NTH3',20),f4,f,'_fill'+f)
    if top:
        cubic(80,24,f4,'D','_fillD')
        for f in 'DE':cubic(opt('NT3',60),opt('NTH3',20),fourth(nb,ab),f,'_fill'+f+'_m4B')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('spin',type=float)
    for k in ('m4_radial','m4_angular','weyl_radial','weyl_exterior','neutral_radial','neutral_angular'):p.add_argument(k,type=int)
    p.add_argument('--top',action='store_true');p.add_argument('--plan',action='store_true')
    p.add_argument('--directory',type=Path,help='New directory for the metric grids and source solves')
    a=p.parse_args()
    jobs=stages(a.spin,a.m4_radial,a.m4_angular,a.weyl_radial,a.weyl_exterior,a.neutral_radial,a.neutral_angular,a.top)
    if a.plan:
        print(json.dumps(jobs,indent=2));sys.exit()
    if not a.directory:p.error('Choose a new --directory to hold the field arrays.')
    case=a.directory.resolve();case.mkdir(parents=True,exist_ok=False)
    work=Path(__file__).resolve().parent
    shutil.copytree(work,case/'work',ignore=shutil.ignore_patterns('__pycache__'))
    (case/'data').mkdir()
    for module,args,settings in jobs:
        env={**os.environ,**settings,'PYTHONPATH':str(work.parents[2]),'MIXED_WORKERS':os.environ.get('MIXED_WORKERS','1')}
        for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):env[key]='1'
        subprocess.run([sys.executable,'-B',module,*args],cwd=case/'work',env=env,check=True)
