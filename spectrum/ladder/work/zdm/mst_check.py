"""Independent two-sided MST scattering calculation and very-near-extremal test.

Two-sided recurrence of MST and the Sasaki-Tagoshi matching formula, arXiv:gr-qc/0306120, Eqs. (154)-(159). The powers of 2*u*eps
use the branch reached from positive real frequency. A common nonzero factor
in the two K's is dropped. chi is supplied through x=1-chi as a decimal.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from mpmath import mp
from leaver_mp import DATA, angular
from matched import shifts, cubic


def mst_terms(nu,tau,e,chi,m,size,angular_eval=angular):
    s = -2
    u = m*chi + e*tau
    c = chi*u/2
    lam = angular_eval(c,m,20) + c*c - 2*m*c + s*(s+1)
    def al(L):
        return mp.j*u*e*((L+1+s)**2+u*u)*(L+1+mp.j*tau)/((L+1)*(2*L+3))
    def be(L):
        return L*(L+1)-lam+u*u+u*e*tau*(1+(s*s+u*u)/(L*(L+1)))
    plus, minus = {}, {}
    right = left = 0
    for j in range(size,0,-1):
        right = -al(-nu-j-1)/(be(nu+j)+al(nu+j)*right)
        left = -al(nu-j)/(be(nu-j)+al(-nu+j-1)*left)
        plus[j] = right
        minus[j] = left
    eq = be(nu) + al(nu)*right + al(-nu-1)*left
    return eq,plus,minus


def connection(nu,tau,u,e,plus,minus):
    s = -2
    xi, xb = s-mp.j*u,s+mp.j*u
    factor = (2*u*e)**(-nu) * mp.gamma(2*nu+1)*mp.gamma(2*nu+2)
    factor *= mp.rgamma(nu+1-xb)*mp.rgamma(nu+1-xi)*mp.rgamma(nu+1-mp.j*tau)
    # Successive ratios of C_(n,n)/C_(0,0) and D_(-n,n)/D_(0,0), r=0.
    a = b = num = den = 1
    for j in range(1,len(plus)+1):
        a *= -plus[j]*(2*nu+j)*(nu+j+xb)*(nu+j+mp.j*tau)/(j*(nu+j-xb)*(nu+j-mp.j*tau))
        b *= (minus[j]
              *(-2*nu-2+j)*(-nu+xi+j-1)/(j*(-nu-xi+j-1)))
        num += a
        den += b
    return factor*num/den


def solve(x,n,m,size,digits,initial=None):
    mp.dps = digits
    x = mp.mpf(x)
    chi = 1-x
    e = mp.sqrt(x*(2-x))
    d = mp.sqrt(mp.mpf(7*m*m)/4-mp.mpf('2.25')-angular(mp.mpf(m)/2,m,22).real)
    b = shifts(chi,d,[n],m=m)[1][0]
    seed_nu,seed_tau = initial or (-mp.mpf('0.5')-mp.j*d, -d - mp.j*(n+mp.mpf('0.5'))+b)
    def equations(nu,tau):
        u = m*chi+e*tau
        eq,P,Q = mst_terms(nu,tau,e,chi,m,size)
        k = connection(nu,tau,u,e,P,Q)
        kb = connection(-nu-1,tau,u,e,Q,P)
        xi = -2-mp.j*u
        mix = mp.j*mp.exp(-mp.j*mp.pi*nu)*mp.sinpi(nu-xi)/mp.sinpi(nu+xi)
        return eq, k/kb-mix
    ans = mp.findroot(equations,(seed_nu,seed_tau),tol=mp.mpf(10)**(8-digits))
    nu,tau = ans
    return (m*chi+e*tau)/2,(nu,tau)


def rows():
    mp.dps = 45
    from smooth_pole import coefficients, regular_series
    abc = coefficients()
    smooth = cubic([regular_series(abc,n)[3] for n in (0,1)]).real
    xvalues = [mp.mpf(x) for x in ('.01','.005','.002','.001','.0005','.0001','.00005','.00001','1e-6','1e-7','1e-8','1e-9','1e-10','1e-12','1e-14')]
    with (DATA/'zdm_mst.csv').open('w',encoding='utf8',newline='') as file:
        out = csv.writer(file)
        out.writerow(['one_minus_chi','epsilon','w0_re','w0_im','w1_re','w1_im','abs_detuning',
                      'relative','matched_relative','complex_difference_over_abs_detuning','max_refinement','one_neighbor_relative','one_neighbor_complex_error_fraction','smooth_cubic_relative','smooth_plus_matching_relative'])
        for x in xvalues:
            w = []
            one_neighbor = []
            err = mp.mpf('0')
            for n in (0,1):
                w1,st = solve(x,n,2,10,34)
                w2,st = solve(x,n,2,16,45,st)
                w.append(w2)
                wa,_ = solve(x,n,2,1,40,st)
                one_neighbor.append(wa)
                err = max(err, abs(w2-w1))
            d = mp.sqrt(mp.mpf('4.75')-angular(1).real)
            e = mp.sqrt(x*(2-x))
            ref = mp.sqrt(x/2)*cubic(shifts(1-x,d)[1])
            actual = cubic(w)
            assert err < mp.mpf('3e-12')*e, (x,err,e)
            row = [x,e,w[0].real,w[0].imag,w[1].real,w[1].imag,abs(actual),
                   abs(actual)/-w[1].imag,abs(ref)/-w[1].imag,abs(actual-ref)/abs(actual),err,abs(cubic(one_neighbor))/-w[1].imag,
                   abs(cubic(one_neighbor)-actual)/abs(actual),smooth*e**3/-w[1].imag,
                   abs(smooth*e**3+ref)/-w[1].imag]
            out.writerow([mp.nstr(t,27) for t in row])
            file.flush()
            print('1-chi',mp.nstr(x,8),'relative',mp.nstr(row[7],14),
                  'fractional complex error',mp.nstr(row[9],8),'refinement',mp.nstr(err,3),flush=True)


if __name__ == '__main__':
    rows()



