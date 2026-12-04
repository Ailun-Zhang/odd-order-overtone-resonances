from bjkt_helicity import N
import itertools
for name,(n1,n2) in {"0c0":(0,0),"0c1":(0,1)}.items():
    for l in (2,3,4):
        n00,n11,n01,n10=[N(l,n1,n2,0,1,2,-2,a,b,1) for a,b in ((0,0),(1,1),(0,1),(1,0))]
        out=[]
        for c,d in itertools.product((1,-1,1j,-1j),repeat=2):   # c: mirror-odd factor, d: positive-odd factor
            bb=n00+c*d*n11-c*n01-d*n10
            sc=abs(n00)+abs(n11)+abs(n01)+abs(n10)
            out.append((abs(bb)/sc,c,d))
        out.sort(key=lambda t:t[0])
        print(name,l,[(f"{a:.3g}",c,d) for a,c,d in out[:3]])
