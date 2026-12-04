"""Check the amplitude against a Frobenius boundary-value solve and integrate its pole residues."""
import mpmath as mp
from boundary_value import Throat

def main():
    T=Throat(-2,2,"2.050928966178",dps=50)
    h,m=T.h,T.m
    eta=mp.mpc(".031",".017");w=h+1+eta
    def amplitude(nu):
        a=h+1j*m-1j*nu
        return mp.gamma(a)*mp.rgamma(a+1+eta)
    def independent(nu):
        return T.solve(nu,0,w-T.s-1+1j*m)
    frequencies=[T.nu_n(0)+mp.mpc(".4",".2"),T.nu_n(1)+mp.mpc("-.3",".5"),mp.mpc(3,1)]
    scale=independent(frequencies[0])/amplitude(frequencies[0])
    err=max(abs(independent(nu)/(scale*amplitude(nu))-1) for nu in frequencies[1:])
    # Positive counterclockwise orientation. The contour encloses one simple pole.
    def residue(n):
        circle=[mp.mpf(".18")*mp.expj(2*mp.pi*k/72) for k in range(72)]
        return mp.fsum(d*amplitude(T.nu_n(n)+d) for d in circle)/len(circle)
    r0=residue(0)
    errors=[abs(residue(n)/r0-(-1)**n*mp.binomial(eta,n)) for n in range(1,5)]
    eta=mp.mpc(0)
    resonant=[abs(residue(n)/residue(0)) for n in range(1,5)]
    print("Relative amplitude error against the boundary-value solution",mp.nstr(err,5))
    print("Maximum absolute error of R_n/R_0, n=1..4",mp.nstr(max(errors),5))
    print("Maximum overtone residue at zero detuning, relative to R0",mp.nstr(max(resonant),5))
    if max(err,*errors,*resonant)>mp.mpf("1e-28"):raise ArithmeticError("Throat amplitude or residue test failed")

if __name__=="__main__":main()
