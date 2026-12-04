"""Second-order helicity selection test on the BJKT QuadraticRatio table (3 significant figures).
kappa = H+/H- of each parent; U: kappa=0, B: kappa=inf. H- of BB' output is (N00+N11-N01-N10)/4."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from sympy.physics.wigner import wigner_3j
TAB=str(_RELEASE_ROOT / 'third_order_schwarzschild/radial/work/quadratic/upstream/QuadraticRatio.csv')
rows=list(csv.DictReader(open(TAB)))
RE={0:0.37367168441804184,1:0.34671099687916346}
def look(l,l1,l2,n1,n2,p,p1,p2,mi1,mi2):
    for r in rows:
        if [int(r[k]) for k in ("l","l1","l2","n1","n2","p","p1","p2","mirror1","mirror2")]==[l,l1,l2,n1,n2,p,p1,p2,mi1,mi2]:
            return complex(float(r["ReRatioNL"]),float(r["ImRatioNL"]))
    raise KeyError((l,l1,l2,n1,n2,p,p1,p2,mi1,mi2))
def N(l,n1,n2,mi1,mi2,m1,m2,p1,p2,sym):
    l1=l2=2
    p=(l+l1+l2-p1-p2)%2
    inv=(p1==1 and p2==0)
    a=dict(n1=n1,n2=n2,mi1=mi1,mi2=mi2,m1=m1,m2=m2,p1=p1,p2=p2)
    if inv: a=dict(n1=n2,n2=n1,mi1=mi2,mi2=mi1,m1=m2,m2=m1,p1=p2,p2=p1)
    same=False
    om=(-1 if mi1 else 1)*RE[n1]+(-1 if mi2 else 1)*RE[n2]
    if abs(om)<1e-12 and a["mi1"]:
        same=True; a["mi1"],a["mi2"]=1-a["mi1"],1-a["mi2"]; a["m1"],a["m2"]=-a["m1"],-a["m2"]
    v=look(l,2,2,a["n1"],a["n2"],p,a["p1"],a["p2"],a["mi1"],a["mi2"])
    v*=(-1)**(a["m1"]+a["m2"])*float(wigner_3j(l,2,2,-(a["m1"]+a["m2"]),a["m1"],a["m2"]))/sym
    if same: v=(-1)**(l+4)*v.conjugate()
    return v
def report(name,n1,n2,mi1,mi2,m1,m2,ls):
    sym=2 if (n1==n2 and mi1==mi2 and m1==m2) else 1
    for l in ls:
        try:
            n00,n11,n01,n10=[N(l,n1,n2,mi1,mi2,m1,m2,a,b,sym) for a,b in ((0,0),(1,1),(0,1),(1,0))]
        except KeyError as e:
            print(name,l,"missing",e); continue
        bb=(n00+n11-n01-n10)/4; uu=(n00+n11+n01+n10)/4
        scale=(abs(n00)+abs(n11)+abs(n01)+abs(n10))/4
        print(f"{name} L={l}: EE={n00:.4g} OO={n11:.4g} EO={n01:.4g} OE={n10:.4g} | H-(BB')={bb:.3g} H-(UU')={uu:.3g} |BB'|/scale={abs(bb)/scale:.3g}")
report("00 ",0,0,0,0,2,2,[4])
report("11 ",1,1,0,0,2,2,[4])
report("01 ",0,1,0,0,2,2,[4])
report("0c0",0,0,0,1,2,-2,[2,3,4])
report("1c1",1,1,0,1,2,-2,[2,3,4])
report("0c1",0,1,0,1,2,-2,[2,3,4])
report("1c0",1,0,0,1,2,-2,[2,3,4])
