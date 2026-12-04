"""Second-order check of the master-route strain extraction: Bondi shear of b2 vs master functionals of b2."""
import numpy as np, warnings
warnings.filterwarnings("ignore")
import parents as PA
from fields import PairField
from cubic import sphere_pair_field, odd_master, BASIS
from bondi import LaurentSphere
from scri_parents import first_any, shear_helicity
s=LaurentSphere(.023,56,20,20,14)
for pa,pb in ((("E","0"),("O","0")),(("E","0"),("E","0")),(("E","0"),("O","c0")),(("O","0"),("O","c0"))):
    pf=PairField(pa,pb,presc="minus")
    h2=sphere_pair_field(s,pf)
    fa=first_any(s,*pa); fb=first_any(s,*pb)
    ra,rb=-1j*PA.FREQ[pa[1]],-1j*PA.FREQ[pb[1]]; ma,mb=PA.emm(pa[1]),PA.emm(pb[1])
    K=(1,0) if pa!=pb else None
    if pa==pb:
        p2=s.lie(fa[2],ra,ma,-(fa[1]+fa[3])/2,ra,ma)
        tr=np.einsum("xab,nxbc,xcd,nxda->nx",s.inv_omega,fa[3][:,:,2:,2:],s.inv_omega,fa[3][:,:,2:,2:])/(2*s.r[:,None]**2)
    else:
        p2=s.lie(fa[2],ra,ma,-(fb[1]+fb[3])/2,rb,mb)+s.lie(fb[2],rb,mb,-(fa[1]+fa[3])/2,ra,ma)
        tr=2*np.einsum("xab,nxbc,xcd,nxda->nx",s.inv_omega,fa[3][:,:,2:,2:],s.inv_omega,fb[3][:,:,2:,2:])/(2*s.r[:,None]**2)
    rate=-1j*pf.W; M=pf.M
    xi2,b2=s.to_bondi(h2+p2,rate,M,tr)
    for L,par in pf.rad:
        Hm,Hp,cE,cB=shear_helicity(s,b2,L,M)
        mE=s.coeff(s.master(b2,rate,L,M),0); mO=s.coeff(odd_master(s,b2,rate,L,M),0)
        nrm=np.sqrt((L+2)*(L+1)*L*(L-1))/2
        print(pa,pb,(L,par),"shear H-",np.round(Hm,9),"| E:",np.round(nrm*cE,9),"vs ZM",np.round(nrm*mE*1,9),
              "| B(-i):",np.round(-1j*nrm*cB,9),"vs CPM",np.round(-1j*nrm*mO,9),flush=True)
