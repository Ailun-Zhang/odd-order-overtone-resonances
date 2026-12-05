"""Continuous Green integral split at the physical radial band boundaries."""
import numpy as np
import mpmath as mp
from scipy import fft,special,optimize
from radial_pencil import angular,coeffs,coeff_deriv
from residue_functional import samples
from pole_table import ROOT,records

def abg(k, cs):
    c0, c1, c2, c3, c4 = cs
    return ((k+1)*(k+c0), -2*k*k+(c1+2)*k+c3, (k-1)*(k-2+c2)+c4)

def minimal_coefficients(cs, depth=2600):
    a,b,g = abg(np.arange(depth+1), cs)
    ratio = np.zeros(depth+1,complex)
    for k in range(depth,0,-1):
        ratio[k-1] = -g[k]/(b[k]+a[k]*ratio[k])
    return np.r_[1.,np.cumprod(ratio[:-1])]

def fsum(z):
    return complex(mp.fsum(mp.mpc(complex(v)) for v in z))

def continuous(chi,w,c2,g,order):
    ep = np.sqrt(1-chi*chi)
    A,_,Ac = angular(chi*w)
    cs = coeffs(w,chi,ep,A)
    v = minimal_coefficients(cs)
    c0,_,c2L,_,_ = cs
    a,b,c,d,e = coeff_deriv(w,chi,ep,chi*Ac)
    # g is the Chebyshev polynomial interpolating the actual exported samples in t.
    poly = fft.dct(g[::-1],type=2)/len(g)
    poly[0] /= 2
    th = 1j*np.deg2rad(50)
    def drt(t):
        return (1+ep)*(np.expm1(th*t)+t)/(1-t)
    tcut = [optimize.brentq(lambda t: abs(drt(t))-edge,0,1-1e-10,
                            xtol=1e-15) for edge in [ep,1,1/ep,10/ep]]
    zcut = [-max(52,48/c0.real),*special.logit(tcut),8.5]
    X,wt = special.roots_legendre(order)
    bins, dens, absolute = [], [], 0.
    for lo,hi in zip(zcut,zcut[1:]):
        bounds = np.linspace(lo,hi,1+max(1,int(np.ceil((hi-lo)/1.05))))
        dz = np.diff(bounds)[:,None]
        zs = (bounds[:-1,None]+dz*(1+X)/2).ravel()
        t = special.expit(zs)
        dr = drt(t)
        drdt = (1+ep)*np.exp(th*t)*(1+th*(1-t))/(1-t)**2
        u = dr/(dr+2*ep)
        mu = np.exp((c0-1)*np.log(u)+(c2L-c0-2)*np.log(2*ep/(dr+2*ep))+4j*w*ep*(1+dr/(2*ep)))
        jac = (dz*wt/2).ravel()*t*(1-t)*drdt*2*ep/(dr+2*ep)**2
        H = np.polynomial.polynomial.polyval(u,v)
        Hp = np.polynomial.polynomial.polyval(u,np.arange(1,len(v))*v[1:])
        kernel = jac*mu*H
        num = kernel*np.polynomial.chebyshev.chebval(2*t-1,poly)
        den = kernel*((a+b*u+c*u**2)*Hp+(d+e*u)*H)
        bins.append(fsum(num))
        dens.append(fsum(den))
        absolute += sum(abs(num))
    return c2*fsum(v)*np.array(bins)/fsum(dens), absolute/abs(fsum(bins))

def band_values(spin,dense=False,order=78):
    mp.mp.dps=46
    d=records()[spin];W=complex(*d['W3']);w=complex(*d['w221'])
    data=samples(ROOT/'sources'/('spin'+format(spin,'g')+('_dense' if dense else '')+'.csv'))
    c2=angular(spin*W)[1][0]/(4*W*W)
    bins,_=continuous(spin,w,c2,data[:,5]+1j*data[:,6],order)
    return bins,abs(bins)/abs(fsum(bins))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('spin',type=float,nargs='?',default=.99);p.add_argument('--dense',action='store_true')
    args=p.parse_args();bins,weights=band_values(args.spin,args.dense)
    print('Band | complex residue contribution | modulus / total residue modulus')
    for interval,z,ratio in zip(('0 to epsilon','epsilon to 1','1 to 1/epsilon','1/epsilon to 10/epsilon','10/epsilon to infinity'),bins,weights):
        print(f'{interval} | {z:.12g} | {ratio:.9g}')
