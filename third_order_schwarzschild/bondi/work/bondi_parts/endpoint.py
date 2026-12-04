'Shared endpoint data and log finite part for radial source components.'
from functools import lru_cache
from pathlib import Path
import csv
import sys
import numpy as np
from numpy.polynomial import Polynomial as Poly

WORK=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(WORK)]
from frozen_source import apply_pencil
from coupled_metric import DRIVE

DATA=WORK.parent/"data"
COMPONENTS=("direct","44","00","10","20","30","40")


@lru_cache(None)
def constants(component,tag=""):
    with (DATA/("bondi_parts_counterterms"+tag+".csv")).open(encoding="utf-8") as f:
        return {r["term"]:complex(float(r["re"]),float(r["im"])) for r in csv.DictReader(f) if r["component"]==component}


@lru_cache(None)
def scri_coefficients(component,tag=""):
    with (DATA/("bondi_parts_scri"+tag+".csv")).open(encoding="utf-8") as f:
        return np.asarray([complex(float(r["re"]),float(r["im"])) for r in csv.DictReader(f)
                           if r["component"]==component and int(r["power"])>=0])


@lru_cache(None)
def log_profile(degree=10,damping=3.):
    # Clear the Zerilli potential denominator, then recursively set the
    # Taylor coefficients of L(H) to zero. A nonzero drive fixes h[j+1]
    # from the coefficient of sigma**j and the normalization H(0)=1.
    x=Poly([0,1])
    den=(1+.75*x)**2
    p=x*x*(1-x)
    d=2*x-3*x*x-4j*DRIVE*(1-2*x*x)
    potential=(8j*DRIVE*x+16*DRIVE**2*(1+x))*den-Poly([6,3,2.25,.5625])
    def equation(h):
        return den*(p*h.deriv(2)+d*h.deriv())+potential*h
    co=np.zeros(degree+1,complex)
    co[0]=1
    for j in range(degree):
        rem=equation(Poly(co[:j+1])).coef
        co[j+1]=(rem[j] if j<len(rem) else 0)/(4j*DRIVE*(j+1))
    denominator=(1+damping*x)**degree
    numerator=Poly((Poly(co)*denominator).coef[:degree+1])
    difference=Poly((numerator-denominator).coef[1:])
    return (numerator,denominator,difference,numerator.deriv(),denominator.deriv(),
            numerator.deriv(2),denominator.deriv(2))


def log_fields(sigma):
    n,d,difference,n1,d1,n2,d2=log_profile()
    s=np.asarray(sigma)
    dn=d(s)
    h=n(s)/dn
    hp=(n1(s)-h*d1(s))/dn
    hpp=(n2(s)-2*hp*d1(s)-h*d2(s))/dn
    return h,hp,hpp,difference(s)/dn


def log_pencil(sigma,remove_simple_pole=False):
    """L(H log sigma); if requested, add 4i Omega/sigma analytically.

    The latter smooth combination pairs with the isolated raw Laurent pole.
    """
    s=np.asarray(sigma,dtype=complex)
    h,hp,hpp,h_minus_one_over_s=log_fields(s)
    left=apply_pencil(s,h,hp,hpp)
    log_s=np.log(np.where(s==0,1,s))
    val=2*s*(1-s)*hp+(1+(-2+8j*DRIVE)*s)*h-4j*DRIVE*h_minus_one_over_s+left*log_s
    return val if remove_simple_pole else val-4j*DRIVE/s


def scri_counter_source(component,sigma,tag=""):
    """Add to the raw compact forcing away from scri, including finite c0."""
    c=constants(component,tag)
    s=np.asarray(sigma,dtype=complex)
    total=c["log_sigma"]*log_pencil(s)
    for j in range(4):
        v=c[f"c{j}"]*(2/s)**j
        total+=apply_pencil(s,v,-j*v/s,j*(j+1)*v/s**2)
    return total


def regular_at_scri(component,sigma,terms=11,tag=""):
    """Sraw + L(c3 r^3+...+c0+b H log sigma); add horizon source separately."""
    s=np.asarray(sigma,dtype=complex)
    c=constants(component,tag)
    co=scri_coefficients(component,tag)
    return np.polynomial.polynomial.polyval(s,co[:terms])+c["log_sigma"]*log_pencil(s,remove_simple_pole=True)
