"""Compare fixed physical and fixed factored sources at a linearly detuned first overtone."""
import mpmath as mp

def main():
    mp.mp.dps=50
    h=mp.mpc(".5","-2.050928966178");beta=2-h-2j
    def ratio(eta):
        b=beta-eta/2
        I0=mp.beta(b+mp.mpf(".5"),2*h+eta)
        I1=mp.beta(b,2*h+1+eta)*eta*(beta+h)/(beta*(2*h+eta))
        return -beta*I1/I0
    factor=-mp.diff(ratio,0)
    limit=(beta+h)/(2*h)*mp.beta(beta,2*h+1)/mp.beta(beta+mp.mpf(".5"),2*h)
    if abs(factor-limit)>mp.mpf("1e-45"):raise ArithmeticError("Continuation derivative disagrees")
    print(f"Fixed physical / fixed factored source, s=-2: {float(factor.real):.3f}{float(factor.imag):+.3f}i")
    print("(R1/R0)/(-eta) for a source multiplied by (1+eta*u):",
          mp.nstr((mp.beta(beta,2*h+1)/(2*h)-mp.beta(beta+1,2*h+1)/beta)*beta/mp.beta(1+beta,2*h),12))

if __name__=="__main__":main()
