"""Piecewise Chebyshev collocation on a Schwarzschild complex radiation ray.

Nodes t ascend from scri to the horizon. Each subdomain contains its two own
endpoint values. Matching enforces continuity of u and du/dt. No numerical
source differentiation is needed, and sources may be supplied at all nodes.
"""

import numpy as np
from numpy.polynomial import chebyshev as ch
from scipy import sparse
from scipy.sparse.linalg import spsolve

from cut_contour import contour_coefficients


class MultiDomain:
    def __init__(self, ell=2, parity="even", angle=65., degree=20,
                 boundaries=(0.,.10,.30,.60,.85,1.)):
        bounds = np.asarray(boundaries, dtype=float)
        if bounds[0] != 0 or bounds[-1] != 1 or min(np.diff(bounds)) <= 0:
            raise ValueError("Strictly ordered panels must span [0,1]")
        self.ell,self.parity,self.order = ell,parity,degree
        self.a = np.exp(1j*np.deg2rad(angle))
        self.bounds = bounds
        self.angle = angle
        self.size = (degree+1)*(len(bounds)-1)
        self.t = np.empty(self.size)
        X = -np.cos(np.pi*np.arange(degree+1)/degree)
        basis = ch.chebvander(X,degree)
        dbasis = ch.chebvander(X,degree-1) @ ch.chebder(np.eye(degree+1),axis=0)
        d2basis = ch.chebvander(X,degree-2) @ ch.chebder(np.eye(degree+1),m=2,axis=0)
        dX = np.linalg.solve(basis.T,dbasis.T).T
        dXX = np.linalg.solve(basis.T,d2basis.T).T
        self.maps = []
        a0 = sparse.lil_matrix((self.size,self.size),dtype=complex)
        a1,a2 = a0.copy(),a0.copy()
        term = contour_coefficients(ell,parity,self.a)
        self.bweight = np.zeros(self.size,dtype=complex)
        matches = []
        for panel,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
            idx = np.arange(panel*(degree+1),(panel+1)*(degree+1))
            t = (lo+hi+(hi-lo)*X)/2
            self.t[idx]=t
            dt = dX*(2/(hi-lo))
            dt2 = dXX*(2/(hi-lo))**2
            W,A,B0,B1,C0,C1,C2 = [z(t) for z in term]
            # The two endpoints shared by adjacent elements are interface rows.
            keep = np.ones(degree+1,bool)
            keep[0] = panel==0
            keep[-1] = panel==len(bounds)-2
            ident = np.eye(degree+1)
            block0 = A[:,None]*dt2+B0[:,None]*dt+C0[:,None]*ident
            block1 = B1[:,None]*dt+C1[:,None]*ident
            block2 = C2[:,None]*ident
            for matrix,block in zip((a0,a1,a2),(block0,block1,block2)):
                matrix[np.ix_(idx[keep],idx)] = block[keep]
            self.bweight[idx[keep]] = W[keep]
            if panel>0:
                before,dright = matches[-1]
                left = before[-1]; right=idx[0]
                a0[left,left] = 1
                a0[left,right] = -1
                a0[right,before] = dright
                a0[right,idx] = -dt[0]
            matches.append((idx,dt[-1]))
            self.maps.append(idx)
        self.sigma = self.t/(self.a+(1-self.a)*self.t)
        self.a0,self.a1,self.a2=(m.tocsc() for m in (a0,a1,a2))
        self.border = self.maps[len(self.maps)//2][degree//2]
        self.unit = np.zeros(self.size)
        self.unit[self.border]=1.
        self.E = np.zeros(self.size)
        self.E[0]=1.

    def operator(self,w):
        return self.a0+w*self.a1+w*w*self.a2

    def source_rhs(self,source):
        values = source(self.sigma) if callable(source) else np.asarray(source)
        return self.bweight*values

    def solve(self,w,source):
        return spsolve(self.operator(w),self.source_rhs(source))

    def outgoing(self,w,rhs):
        return spsolve(self.operator(w),rhs)[0]

    def bordered(self,w):
        return sparse.bmat([[self.operator(w),sparse.csc_matrix(self.unit[:,None])],
                            [sparse.csc_matrix(self.E[None,:]),None]],format="csc")

    def mode(self,w):
        norm=np.zeros(self.size+1,complex); norm[-1]=1.
        border=self.bordered(w)
        v=spsolve(border,norm)
        left=spsolve(border.T.tocsc(),norm)[:-1]
        slope=left@((self.a1+2*w*self.a2)@v[:-1])
        return v[:-1],left,v[-1],slope

    def spectral_pole(self,guess):
        w=complex(guess)
        for _ in range(8):
            _,_,rem,slope=self.mode(w)
            # A(w)v+lambda*e=0 with E v=1, so lambda'=-left A'v.
            step=rem/slope
            w+=step
            if abs(step)<3e-13:
                break
        return w

    def algebraic_residue(self,w,rhs):
        _,left,_,slope=self.mode(w)
        return (left@rhs)/slope

    def source_functionals(self,drive,poles):
        """Rows (u_drive,R_n) acting directly on full nodal *unweighted* S."""
        left=spsolve(self.operator(drive).T.tocsc(),self.E)
        result=[left*self.bweight]
        for p in poles:
            _,left,_,slope=self.mode(p)
            result.append(left*self.bweight/slope)
        return np.asarray(result)


class StrainObservable:
    """Expose z=sqrt(6)*(u(0)+D) with the regular counterterm fixed in the scan."""
    def __init__(self,radial,D):
        self.radial,self.D=radial,D
        self.ell,self.parity,self.order=radial.ell,radial.parity,radial.order

    def outgoing(self,w,rhs):
        return np.sqrt(6)*(self.radial.outgoing(w,rhs)+self.D)

    def algebraic_residue(self,w,rhs):
        return np.sqrt(6)*self.radial.algebraic_residue(w,rhs)
