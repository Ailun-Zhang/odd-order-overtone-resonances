"""Angular and radial pencils for the bilinear Kerr residue functional."""
from functools import lru_cache
import mpmath as mp
import numpy as np
from scipy import linalg

@lru_cache(None)
def angular_matrices(lmax):
    # Multiplication by cos(theta), including the virtual lmax+1 state in X^2.
    l = np.arange(2, lmax + 2)
    x = np.diag(4 / (l * (l + 1)))
    off = (l[1:]**2 - 4) / (l[1:] * np.sqrt(4*l[1:]**2-1))
    x += np.diag(off, 1) + np.diag(off, -1)
    return np.diag(l[:-1]*(l[:-1]+1)-2), x[:-1, :-1], (x @ x)[:-1, :-1]

def angular(c, lmax=18):
    base, x, x2 = angular_matrices(lmax)
    eig, vec = linalg.eig(base - 4*c*x - c*c*x2)
    j = np.argmax(abs(vec[0, :]))
    b = vec[:, j] * np.exp(-1j*np.angle(vec[0, j]))
    # Analytic derivative uses the transpose of this complex symmetric pencil.
    dA = b @ ((-4*x-2*c*x2) @ b) / (b @ b)
    return eig[j], b, dA

def coeffs(w, chi, ep, A):
    D = (w-chi)/ep
    return (3-2j*w-2j*D, -4+4j*w*(2+ep)+4j*D, 1-6j*w-2j*D,
            4*w*w*(4+2*ep-chi*chi/4)-4*chi*w+1+2j*(2+ep)*w-A+(8*w+2j)*D,
            -1-8*w*w+2j*w-(8*w+2j)*D)

def coeff_deriv(w, chi, ep, Aw):
    Dp = (16*w-8*chi+2j)/ep
    return (-2j*(1+1/ep), 4j*(2+ep+1/ep), -6j-2j/ep,
            8*w*(4+2*ep-chi*chi/4)-4*chi+2j*(2+ep)-Aw+Dp,
            -16*w+2j-Dp)

@lru_cache(None)
def angular_bands(L):
    x = [mp.mpf(4)/(l*(l+1)) for l in range(2, L+2)]
    t = [mp.mpf(l*l-4)/(l*mp.sqrt(4*l*l-1)) for l in range(2, L+2)]
    return x, t

def mp_angular(c, guess, L=23):
    x, t = angular_bands(L)
    diag = [l*(l+1)-2-4*c*x[i]-c*c*(x[i]**2+t[i]**2+t[i+1]**2)
            for i,l in enumerate(range(2,L+1))]
    off = [-4*c*t[i+1]-c*c*t[i+1]*(x[i]+x[i+1]) for i in range(L-2)]
    far = [-c*c*t[i+1]*t[i+2] for i in range(L-3)]
    def schur(z):
        d, e = [v-z for v in diag], off.copy()
        for j in range(len(d)-1, 0, -1):
            d[j-1] -= e[j-1]**2/d[j]
            if j >= 2:
                d[j-2] -= far[j-2]**2/d[j]
                e[j-2] -= far[j-2]*e[j-1]/d[j]
        return d[0]
    return mp.findroot(schur, (guess, guess+mp.mpf(".0001")), verify=False)

class PrecisionGrid:
    """High precision pencil and left/right solves with iteratively refined LU."""
    def __init__(self, chi, N):
        self.N, self.chi = N, mp.mpf(str(chi))
        self.ep = ep = mp.sqrt(1-self.chi**2)
        ang = -mp.j*mp.pi*50/180
        th = [mp.pi*(i+mp.mpf(".5"))/N for i in range(N)]
        t = [mp.sin(x/2)**2 for x in th]
        bw = [(-1)**i*mp.sin(x) for i,x in enumerate(th)]
        self.end = [b/(1-ti) for b,ti in zip(bw,t)]
        self.start = [b/ti for b,ti in zip(bw,t)]
        self.end = mp.matrix(self.end)/mp.fsum(self.end)
        self.start = mp.matrix(self.start)/mp.fsum(self.start)
        self.u, self.D, self.K = [], mp.matrix(N), mp.matrix(N)
        for i,ti in enumerate(t):
            ex = mp.exp(ang*ti)/(1+ep)
            R, Rt, Rtt = (1-ti)*ex, ((1-ti)*ang-1)*ex, ((1-ti)*ang**2-2*ang)*ex
            rm = 1-ep
            dr = -2*ep/(1-rm*R)**2
            ut, utt = dr*Rt, dr*(Rtt+2*rm*Rt**2/(1-rm*R))
            u = (1-(1+ep)*R)/(1-rm*R)
            self.u.append(u)
            dx = [bw[j]/(bw[i]*(ti-t[j])) if j!=i else 0 for j in range(N)]
            dx[i] = -mp.fsum(dx)
            d2 = [2*dx[j]*(dx[i]-1/(ti-t[j])) if j!=i else 0 for j in range(N)]
            d2[i] = -mp.fsum(d2)
            for k in range(N):
                self.D[i,k] = dx[k]/ut
                self.K[i,k] = u*(1-u)**2*(d2[k]-utt/ut*dx[k])/ut**2

    def weights(self,w):
        N = self.N
        c = self.chi*w
        guess = complex(angular(complex(c))[0])
        A = mp_angular(c,guess)
        Aw = self.chi*mp.diff(lambda v: mp_angular(v,guess),c)
        c0,c1,c2,c3,c4 = coeffs(w,self.chi,self.ep,A)
        d0,d1,d2,d3,d4 = coeff_deriv(w,self.chi,self.ep,Aw)
        M = mp.matrix(N+1)
        for i,u in enumerate(self.u):
            B = c0+c1*u+c2*u*u
            for j in range(N):
                M[i,j] = self.K[i,j]+B*self.D[i,j]
            M[i,i] += c3+c4*u
            M[N,i], M[i,N] = self.start[i], 1
        rhs = mp.matrix(N+1,1)
        rhs[N] = 1
        v, l = [self.solve(mat,rhs) for mat in (M,M.T)]
        vr = v[:N,:]
        dv = self.D*vr
        norm = mp.fsum(l[i]*((d0+d1*u+d2*u*u)*dv[i]+(d3+d4*u)*vr[i]) for i,u in enumerate(self.u))
        mult = mp.fdot(self.end,vr)/norm
        return [mult*l[i] for i in range(N)]

    @staticmethod
    def solve(mat,rhs):
        lu = linalg.lu_factor(np.array(mat.tolist(),complex))
        x = mp.matrix(rhs.rows,1)
        for _ in range(5):
            resid = rhs-mat*x
            if max(map(abs,resid))<mp.mpf("1e-33"):
                return x
            correction = linalg.lu_solve(lu,np.array(list(resid),complex))
            x += mp.matrix([complex(v) for v in correction])
        if max(map(abs,rhs-mat*x))>mp.mpf("1e-32"):
            raise ArithmeticError("Insufficient refinement")
        return x
