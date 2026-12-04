"""Separate the two-connection pole and the one-connection MST pole.

Follow the fundamental at four nearly equal leading reflection phases. The
logarithmic derivative examined here concerns the linear spectrum only.
All roots are solved afresh. The leading implicit gamma-function shift is
used to avoid magnifying an O(b^2) subtraction by an extra inverse epsilon.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
from pathlib import Path
import numpy as np
from scipy import linalg, optimize, special
from spectrum import M, SPIN, constants, angular_matrices, pole, reflected

HERE = Path(__file__).resolve().parent


def smooth(eps, n, size, depth, delta, eta):
    spin = np.sqrt(1-eps*eps)
    free,u,u2 = angular_matrices(size)
    v0 = -.5-1j*delta
    def diagonal_residual(v):
        t = -1j*(v+n+1)
        freq = M*spin+eps*t
        c = spin*freq/2
        aa = linalg.eigvals(free-4*c*u-c*c*u2)
        sep = aa[np.argmin(abs(aa-.54))]+c*c-2*M*c
        def a(j):
            return (1j*freq*eps*((j+1+SPIN)**2+freq**2)*(j+1+1j*t)
                    /((j+1)*(2*j+3)))
        def b(j):
            return (j*(j+1)-sep-SPIN*(SPIN+1)+freq**2+
                    freq*eps*t*(1+(SPIN**2+freq**2)/(j*(j+1))))
        left,right = 0j,0j
        for k in range(depth,0,-1):
            vl,vr = v-k,v+k
            left = -a(vl)/(b(vl)+a(-vl-1)*left)
            right = -a(-vr-1)/(b(vr)+a(vr)*right)
        return b(v)+a(-v-1)*left+a(v)*right
    base = n+.5-1j*delta
    seed = v0+eps*(eta-1)*base
    root = optimize.newton(diagonal_residual,seed,x1=seed+1.e-4j,tol=1.e-13)
    return 1j*M*spin+(1+eps)*(root+n+1),root


def leading_reflection(eps,delta):
    chi = np.sqrt(1-eps*eps)
    scale = 2*(1+eps)/np.sqrt(2*(1+chi))  # h_a / kappa
    b1 = reflected(eps,delta,0)/(1j*scale)
    c = b1*special.gamma(2j*delta)/1j
    def eq(b):
        return special.rgamma(-1j*b)-c*special.rgamma(2j*delta-1j*b)
    b = optimize.newton(eq,b1,x1=b1*(1+1.e-3),tol=1.e-16)
    return 1j*scale*b


if __name__ == '__main__':
    _,_,delta,eta,_ = constants()
    print('2 nu_1 =',2*(eta-1)*(.5-1j*delta))
    old = None
    with (HERE/'matching_log.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['eps','n','nu_slope','smooth_cutoff_diff','QNM_cutoff_diff',
                         'reflected_ratio','(ratio-1)/eps','interphase_log_slope'])
        for j in range(4):
            eps = .015*np.exp(-j*np.pi/delta)
            ss,nu = smooth(eps,0,19,10,delta,eta)
            ss_low,_ = smooth(eps,0,14,6,delta,eta)
            coarse,_,_ = pole(eps,0,ss,16,int(40/eps))
            exact,_,_ = pole(eps,0,coarse,21,int(80/eps))
            ratio = (exact-ss)/leading_reflection(eps,delta)
            corr = (ratio-1)/eps
            slope = None if old is None else (corr-old)/(-np.pi/delta)
            row = (eps,0,(nu+.5+1j*delta)/eps,abs(ss-ss_low),
                   abs(exact-coarse),ratio,corr,slope)
            writer.writerow(row)
            print(*row,sep='  ',flush=True)
            old = corr
