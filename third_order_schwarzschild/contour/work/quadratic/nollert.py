"""Outgoing large-index ratio for the banded RWZ horizon-Taylor recurrence."""
import numpy as np
from numpy.polynomial import polynomial as P


def nollert_ratio(a, b, c, omega, n, side, order=8):
    """Solve the homogeneous recurrence order by order in t=1/sqrt(n)."""
    count = order+3
    def mul(u, v):
        return np.convolve(u,v)[:count]
    def inv(f):
        out = np.zeros(count,complex)
        out[0] = 1/f[0]
        for k in range(1,count):
            out[k] = -np.dot(f[1:k+1],out[k-1::-1])/f[0]
        return out
    def shifted(co,shift):
        # (n+shift)^(-p/2) = t^p (1+shift*t^2)^(-p/2).
        out=np.zeros(count,complex)
        for p,v in enumerate(co):
            if v == 0: continue
            for j in range((count-1-p)//2+1):
                factor = 1.0
                for k in range(j):
                    factor *= (-p/2-k)/(k+1)
                out[p+2*j] += v*factor*shift**j
        return out
    weights={}
    for d,coef in enumerate((c,b,a)):
        for k,ck in enumerate(coef):
            off=d-k
            if ck ==0: continue
            w=weights.setdefault(off,np.zeros(count,complex))
            if d==0:
                w[4]+=ck
            elif d==1:
                w[2]+=ck; w[4]+=ck*off
            else:
                w[0]+=ck; w[2]+=ck*(2*off-1); w[4]+=ck*off*(off-1)
    def residual(co):
        out=np.zeros(count,complex)
        for off,w in weights.items():
            ratio=np.zeros(count,complex); ratio[0]=1
            for j in range(min(0,off),max(0,off)):
                this=shifted(co,j)
                ratio=mul(ratio,this if off>0 else inv(this))
            out+=mul(w,ratio)
        return out
    co=np.zeros(order+1,complex)
    co[0]=1
    q=np.sqrt(complex(-4j*omega))
    if omega.real==0:
        q=side*1j*np.sqrt(4*abs(omega.imag))
    co[1]=-q
    for p in range(2,order+1):
        r0=residual(co)[p+1]
        co[p]=1
        r1=residual(co)[p+1]
        co[p]=-r0/(r1-r0)
    return P.polyval(n**(-.5),co),co
