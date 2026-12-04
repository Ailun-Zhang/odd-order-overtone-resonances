"""Second-order H-/H+ strains of the helicity pairs of a neutral product (Bondi shear of the transformed metric)."""
import numpy as np, warnings, sys, json
warnings.filterwarnings("ignore")
import parents as PA
from fields import PairField
from cubic import sphere_pair_field
from bondi import LaurentSphere
from scri_parents import first_any, shear_helicity
lab=sys.argv[1] if len(sys.argv)>1 else "c0"; presc=sys.argv[2] if len(sys.argv)>2 else "mean"
s=LaurentSphere(.023,56,20,20,14)
pl=sys.argv[3] if len(sys.argv)>3 else "0"
P=("E",pl); Q=("O",pl); Pm=("E",lab); Qm=("O",lab)
first={k:first_any(s,*k) for k in (P,Q,Pm,Qm)}
basis={}
for a in (P,Q):
    for b in (Pm,Qm):
        pf=PairField(a,b,presc=presc)
        basis[a[0]+b[0]]=(pf,sphere_pair_field(s,pf))
W=basis["EE"][0].W; M=0; rate=-1j*W
hel={"U+":{P:.5,Q:.5},"B+":{P:.5,Q:-.5},"U-":{Pm:.5,Qm:-.5},"B-":{Pm:.5,Qm:.5}}
out={}
for x in ("U+","B+"):
    for yv in ("U-","B-"):
        ca,cb=hel[x],hel[yv]
        h2=sum(ca[a]*cb[b]*basis[a[0]+b[0]][1] for a in ca for b in cb)
        fa=[sum(ca[a]*first[a][i] for a in ca) for i in (1,2,3)]
        fb=[sum(cb[b]*first[b][i] for b in cb) for i in (1,2,3)]
        ra,rb=-1j*PA.FREQ[pl],-1j*PA.FREQ[lab]
        p2=s.lie(fa[1],ra,2,-(fb[0]+fb[2])/2,rb,-2)+s.lie(fb[1],rb,-2,-(fa[0]+fa[2])/2,ra,2)
        tr=2*np.einsum("xab,nxbc,xcd,nxda->nx",s.inv_omega,fa[2][:,:,2:,2:],s.inv_omega,fb[2][:,:,2:,2:])/(2*s.r[:,None]**2)
        xi2,b2=s.to_bondi(h2+p2,rate,M,tr)
        for L in (2,3,4):
            Hm,Hp,_,_=shear_helicity(s,b2,L,M)
            out[f"{x}{yv} L{L}"]=(Hm,Hp)
for L in (2,3,4):
    tot=sum(out[f"{x}{yv} L{L}"][0] for x in ("U+","B+") for yv in ("U-","B-"))
    print(f"[{lab} {presc}] L={L} total H- {tot:.9f}")
    for x in ("U+","B+"):
        for yv in ("U-","B-"):
            Hm,Hp=out[f"{x}{yv} L{L}"]
            print(f"     {x}{yv}: H- {Hm:+.9f}   H+ {Hp:+.9f}")
json.dump({k:[v[0].real,v[0].imag,v[1].real,v[1].imag] for k,v in out.items()},open(f"../../data/second_helicity_{pl}{lab}_{presc}.json","w"),indent=1)
