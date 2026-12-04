"""Linearized Einstein map for the even l=1, m=0 sector with fields h_tt,h_tr,h_rr,j_t,j_r,K (values,dr,drr)."""
import numpy as np, itertools
import parents as PA
from curvature import einstein, metric_jet
from projections import ylm, angular_jet, quadrature, background
from phase_source import projections
import sympy as sp
U=sp.symbols("u",real=True)
W=-0.17792463137786j
def metric_l1(u,r,jets,omega=W):
    y=ylm(1,0); S=1-U**2
    jy=angular_jet(y)(u); jdu=angular_jet(sp.diff(y,U))(u)
    jS=angular_jet(y/S)(u); jSS=angular_jet(S*y)(u)
    htt,htr,hrr,jt,jr,K=jets
    r2=np.array([r*r,2*r,2.]);
    r2K=np.array([r*r*K[0],2*r*K[0]+r*r*K[1],2*K[0]+4*r*K[1]+r*r*K[2]])
    return metric_jet(u,[(0,0,htt,jy),(0,1,htr,jy),(1,1,hrr,jy),(0,2,jt,jdu),(1,2,jr,jdu),
                         (2,2,r2K,jS),(3,3,r2K,jSS)],omega,0)
u,wts=quadrature(10)
r=5.3+0.7j
names=["htt","htr","hrr","jt","jr","K"]
M=np.zeros((6,18),complex)
for col in range(18):
    jets=[np.zeros(3,complex) for _ in range(6)]
    jets[col//3][col%3]=1.
    jets=[np.array([[v] for v in j]) for j in jets]
    h=metric_l1(np.tile(u,1),r,[j[:,0] for j in jets])
    bg=background(np.repeat(np.array([r]),len(u)),u)
    G=einstein({(0,):bg,(1,):h},((0,),(1,)))[(1,)]
    q=projections(np.array([r]),u,wts,-G,1,0)
    for i,k in enumerate(["Qtt","Qtr","Qrr","Qt","Qr","Qb"]):
        M[i,col]=q[k][0]
np.set_printoptions(linewidth=200,precision=3,suppress=True)
lab=[f"{n}{d}" for n in names for d in ("","'","''")]
for i,k in enumerate(["Qtt","Qtr","Qrr","Qt","Qr","Qb"]):
    print(k,{lab[j]:np.round(M[i,j],4) for j in range(18) if abs(M[i,j])>1e-12})
