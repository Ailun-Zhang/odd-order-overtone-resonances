'Multiprecision check of the forced Kerr Taylor recurrence in the scalar solver.'
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import argparse
import csv
import math
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import mpmath as mp
import numpy as np
from kerr_scalar import angular_basis

ROOT = Path(__file__).resolve().parents[2]


class Angular:
    def __init__(self, m, size):
        self.m, self.size = m, size
        self.ell = [m + 2 * j for j in range(size)]
        def mix(k):
            return mp.sqrt(mp.mpf(k*k - m*m) / (4*k*k - 1))
        self.diag = [mix(k)**2 + mix(k+1)**2 for k in self.ell]
        self.up = [mix(k+1)*mix(k+2) for k in self.ell[:-1]]

    def eig(self, c):
        m = self.m
        if not c:
            return (mp.mpf(m*(m+1)), [mp.mpf(1)] + [mp.mpf(0)]*(self.size-1))
        diag = [k*(k+1)-c**2*b for k,b in zip(self.ell,self.diag)]
        up = [-c**2*b for b in self.up]
        eigen = diag[0]
        for _ in range(10):
            p, dp = 0, 0
            ratios = []
            for j in range(len(diag)-1, 0, -1):
                denom = diag[j]-eigen-p
                ratios.append(-up[j-1]/denom)
                dp = up[j-1]**2*(1+dp)/denom**2
                p = up[j-1]**2/denom
            correction = (diag[0]-eigen-p)/(-1-dp)
            eigen -= correction
            if abs(correction) < mp.eps*max(10,abs(eigen)):
                break
        vec = [mp.mpf(1)]
        for t in reversed(ratios):
            vec.append(vec[-1]*t)
        norm = mp.sqrt(mp.fsum(q*q for q in vec))
        return eigen, [q/norm for q in vec]


def exact_cube(u):
    """Kronecker substitution with a guaranteed nonoverlap digit width.

    Round real and imaginary coefficients to a common binary fixed-point
    scale with guard bits; then perform the real and imaginary triple
    polynomial convolutions by exact integer multiplication.
    """
    n = len(u)
    magnitude = max(abs(v) for v in u)
    mantissa_bits = mp.mp.prec + 48
    shift = mantissa_bits - mp.frexp(magnitude)[1]
    scaled = [(int(mp.nint(mp.ldexp(v.real, shift))),
               int(mp.nint(mp.ldexp(v.imag, shift)))) for v in u]
    # At most 2*n**2 terms of absolute size 2**(3*mantissa_bits).
    width = 3*mantissa_bits + 2*n.bit_length() + 5
    base = 1 << width
    mask, half = base-1, base>>1
    real, imag = 0, 0
    for a,b in reversed(scaled):
        real = (real << width)+a
        imag = (imag << width)+b
    abs2 = real*real+imag*imag
    re, im = real*abs2, imag*abs2
    out = []
    for _ in range(n):
        a, b = re & mask, im & mask
        if a >= half:
            a -= base
        if b >= half:
            b -= base
        re, im = (re-a)>>width, (im-b)>>width
        out.append(3*mp.mpc(mp.ldexp(mp.mpf(a), -3*shift),
                            mp.ldexp(mp.mpf(b), -3*shift)))
    return out


class Leaver:
    def __init__(self, spin, m, depth, size):
        self.a, self.m, self.N = mp.mpf(spin), m, depth
        eps = mp.sqrt(1-self.a**2)
        self.rp, self.rm, self.d = 1+eps, 1-eps, 2*eps
        self.angular = Angular(m, size)
        self.Nang = size

    def back(self, w):
        """D(w), homogeneous ratios, elimination factors, angular vector."""
        a,m,rp,d,N = self.a,self.m,self.rp,self.d,self.N
        A,vec = self.angular.eig(a*w)
        sig = (2*rp*w-a*m)/d
        b0 = 1-2j*sig
        b1 = -2*b0+2*(1j*w*d+2j*w-1)
        b2 = b0-2*(2j*w-1)
        c0 = 1j*w*d+2j*w-1+4*w*d*sig-(4j*w-1)*2j*sig+2*a*m*w-a*a*w*w-A
        c1 = -(4j*w-1)*b0
        t = 1-mp.sqrt(-2j*w*d/N)+(-mp.mpf(3)/4-2j*w*rp)/N
        ratios = [0]*(N+1)
        pivot = [0]*(N+1)
        up = [0]*(N+1)
        for j in range(N, 0, -1):
            u = (j+1)*(j+b0)
            piv = -2*j*(j-1)+b1*j+c0+u*t
            t = -((j-1)*(j-2+b2)+c1)/piv
            ratios[j], pivot[j], up[j] = t, piv, u
        up[0] = b0
        pivot[0] = c0+b0*t
        return pivot[0],ratios,pivot,up,vec

    def center(self, n):
        a = float(self.a)
        r = 2*(1+math.cos(2*math.acos(-a)/3))
        orbital, decay = 1/(r**1.5+a), math.sqrt(3)*(r-1)/(r*(r+3))
        seed = mp.mpc(self.m*orbital+.5*decay, -(n+.5)*decay)
        # The smallest observable detuning is O(1/m); solve strictly more
        # accurately than requested print precision and use back-substitution.
        fun = lambda w: self.back(w)[0]
        sol = mp.findroot(fun,(seed,seed+mp.mpc(".0001",".0001")),
                          tol=mp.mpf(10)**(-min(35,mp.mp.dps-12)), verify=False,
                          maxsteps=19)
        if abs(sol-seed) > .45*decay:
            raise ArithmeticError(f"branch mismatch for m={self.m},n={n}: {sol}, {seed}")
        return sol

    @staticmethod
    def mode(ratios):
        vals = [mp.mpf(1)]
        for t in ratios[1:]:
            vals.append(vals[-1]*t)
        return vals

    def source(self, w0):
        _,ratios,_,_,vec = self.back(w0)
        u = self.mode(ratios)
        s = mp.fsum(u)
        u = [q/s for q in u]
        self.parent_tail = abs(u[-1])
        self.parent_sum_cond = mp.fsum(abs(q) for q in u)
        prod = exact_cube(u)
        g = prod + [mp.mpf(0),mp.mpf(0)]
        # The trailing indexed entries supply zeros for j=-1,-2.
        self.f0 = [(self.rp**2*g[j]-2*self.rp*self.rm*g[j-1]+self.rm**2*g[j-2])/self.d**2 for j in range(len(prod))]
        self.f2 = [self.a**2*(g[j]-2*g[j-1]+g[j-2])/self.d**2 for j in range(len(prod))]
        _,_,harm,mu,weights = angular_basis(self.m,self.Nang)
        s0 = np.array([complex(q) for q in vec]) @ harm
        cube = weights*s0*abs(s0)**2
        self.proj0 = [mp.mpc(complex(q)) for q in harm @ cube]
        self.proj2 = [mp.mpc(complex(q)) for q in harm @ (mu**2*cube)]

    def forcing(self, w):
        det,ratios,pivot,up,vec = self.back(w)
        ang0 = mp.fdot(vec,self.proj0)
        ang2 = mp.fdot(vec,self.proj2)
        rhs = [ang0*f+ang2*g for f,g in zip(self.f0,self.f2)]
        n = self.N
        part = [mp.mpf(0)]*(n+2)
        for j in range(n,0,-1):
            part[j] = (rhs[j]-up[j]*part[j+1])/pivot[j]
        numerator = rhs[0]-up[0]*part[1]
        return det,numerator,ratios,part

    def residue(self, w):
        det,num,rats,part = self.forcing(w)
        h = mp.mpf(10)**(-min(17,(mp.mp.dps-4)//3))
        deriv = (self.back(w+h)[0]-self.back(w-h)[0])/(2*h)
        return num*mp.fsum(self.mode(rats))/deriv, abs(det/deriv)

    def transfer(self, w):
        det,num,rats,part = self.forcing(w)
        val = [num/det]
        for j in range(1,self.N+1):
            val.append(rats[j]*val[-1]+part[j])
        s = mp.fsum(val)
        return s,mp.fsum(abs(q) for q in val)/abs(s)

    def run(self):
        w0,w1 = (self.center(n) for n in (0,1))
        self.source(w0)
        r0,err0 = self.residue(w0)
        r1,err1 = self.residue(w1)
        drive=2*w0-w0.conjugate()
        d=drive-w1
        z,cond=self.transfer(drive)
        zp=r1/d
        F=abs(zp)/(abs(zp)+abs(z-zp))
        row=dict(chi=float(self.a),ell_m=self.m,L=self.m+.5,radial_depth=self.N,
                 angular_size=self.Nang,decimal_digits=mp.mp.dps,
                 root_correction_max=float(max(err0,err1)),parent_Taylor_tail=float(self.parent_tail),
                 parent_scri_sum_cond=float(self.parent_sum_cond),driven_scri_sum_cond=float(cond))
        for name,v in (("omega0",w0),("omega1",w1),("Delta",d),("R0",r0),("R1",r1),
                       ("zpole",zp),("z_direct",z)):
            row[name+"_re"],row[name+"_im"],row[name+"_abs"]=map(float,(v.real,v.imag,abs(v)))
        row["ratio_abs"],row["pole_fraction"]=map(float,(abs(r1/r0),F))
        return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spin",nargs="+",default=["0","0.7"])
    parser.add_argument("--ell",nargs="+",type=int,default=[2,3,4,6,8,12,16,24,32,48,64])
    parser.add_argument("--digits",type=int,default=56)
    parser.add_argument("--depth",type=int,default=360)
    parser.add_argument("--angular",type=int,default=12)
    parser.add_argument("--out",default="independent_leaver.csv")
    args=parser.parse_args()
    mp.mp.dps=args.digits
    with (ROOT/"data"/args.out).open("w",newline="",encoding="utf-8") as f:
        writer=None
        for spin in args.spin:
            for ell in args.ell:
                r=Leaver(spin,ell,args.depth,args.angular).run()
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(r))
                    writer.writeheader()
                writer.writerow(r)
                f.flush()
                print(spin,ell,"|R1|",r["R1_abs"],"ratio",r["ratio_abs"],
                      "F",r["pole_fraction"],"condition",r["driven_scri_sum_cond"],flush=True)


if __name__=="__main__":
    main()
