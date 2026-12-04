'Retarded-to-hyperboloidal Bondi source shift from radial.'
from bondi import rate,KC


def endpoint(space,z,coeff):
    # Original Regge-Wheeler-gauge waveform is exp(i Omega r*) times raw;
    # the compactified waveform is multiplied by exp[i Omega (r*−h)].
    f=space.f; x=space.x; k=rate(KC)
    phase=f**(-4*k)
    c=sum(v*x**j for j,v in coeff.items())
    v=2*f*x*x*(12+12*x+18*x*x+9*x**3)/(2+3*x)**2
    ret=c/phase
    d=f*space.dr(ret)
    lc=f*space.dr(d)-2*k*d-v*ret
    reg=(z['raw']+lc)*phase/(x*x*f)
    return reg

