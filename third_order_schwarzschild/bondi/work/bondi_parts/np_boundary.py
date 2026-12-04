"""Quadratic neutral low-mode tests of Khera--Yang PDF Eqs. (A15), (A17).

The affine outgoing null tetrad has ell=partial_r, n=partial_u-f partial_r/2,
ell.n=-1 and m.mb=1. C(ell,n,ell,n)=2 Re(Psi2), as calibrated on positive M.
Outputs include angular averages, normalized Y00 and axial spin-one Y10 coefficients.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
sys.dont_write_bytecode=True
from compute_parts import (LaurentSphere,K1,first,second_fields,rate,emm,
                           key_lies,write_rows)
from curvature import einstein
from projections import sphere
import numpy as np

AB=(1,1)
BG=(0,0)


def values(space):
    k=rate(AB)
    g=space.g0()
    inv=np.linalg.inv(g)
    p={i:first(space,mirror=i==(0,1)) for i in K1}
    b1={i:v[3] for i,v in p.items()}
    xi1={i:v[2] for i,v in p.items()}
    h1={i:v[1] for i,v in p.items()}
    h2=second_fields(space,p)[AB]
    direct=key_lies(space,xi1,{j:-(h1[j]+b1[j])/2 for j in K1})[AB]
    def product(a,b):
        return np.einsum("vab,nvbc,vcd,nvda->nv",space.inv_omega,a,space.inv_omega,b)
    a=b1[(1,0)][:,:,2:,2:]
    b=b1[(0,1)][:,:,2:,2:]
    tr=(product(a,b)+product(b,a))/(2*space.r[:,None]**2)
    _,b2=space.to_bondi(direct+h2,k,0,tr)
    # At first order vacuum Bondi and affine outgoing gauges coincide locally.
    # At second order shift the areal r to an affine parameter. The integration
    # constant in xi^r is set to zero, keeping the vanishing order-r trace.
    xi=np.zeros(g.shape[:3],complex)
    xi[:,:,1]=-space.primitive(b2[:,:,0,1])
    h=b2-space.lie(xi,k,0,g,0,0)

    def jet(i,field):
        d=space.deriv(field,rate(i),emm(i))
        dd=space.deriv(d,rate(i),emm(i))
        return tuple(a.reshape((-1,)+a.shape[2:]) for a in (field,d,dd))

    jets={BG:jet(BG,g),**{i:jet(i,h) for i,h in b1.items()}}
    eff=-einstein(jets,(BG,(1,0),(0,1),AB))[AB].reshape(g.shape)
    # compute linear curvature of h2 alone, with a dummy jet label for which
    # the physical time/angle derivatives have already been taken at AB.
    # Project before differentiation. High angular derivatives of spurious
    # high-L errors otherwise leak into a projected spherical scalar.
    angular_trace=np.einsum("vab,nvab->nv",space.inv_omega,h[:,:,2:,2:])/2
    mono=np.zeros_like(h)
    mono[:,:,0,0]=(h[:,:,0,0]@space.w/2)[:,None]
    mono[:,:,2:,2:]=(angular_trace@space.w/2)[:,None,None,None]*space.omega
    linear=einstein({BG:jets[BG],(1,0):jet(AB,mono)},(BG,(1,0)))[1,0].reshape(g.shape)
    # eff equals 8 pi T_eff. Its indices and trace use the Schwarzschild background.
    # For either eff or linear the trace reversal yields the linear Ricci tensor.
    def ricci(source):
        scalar=-np.einsum("nvij,nvij->nv",inv,source)
        return source+g*scalar[:,:,None,None]/2,scalar
    # Axial dipole projection in OLC has only h_(uA)=v(u,r) X_A^{10}.
    # The round-sphere axial covector X_phi = -(1-z*z) d_z Y10.
    X=np.broadcast_to(sphere(1,0)(space.u)[4],space.u.shape)
    dip=np.zeros_like(h)
    v1=np.sum(2*np.pi*space.w*X/(1-space.u**2)*h[:,:,0,3],axis=1)/2
    dip[:,:,0,3]=dip[:,:,3,0]=v1[:,None]*X[None]
    lin1G=einstein({BG:jets[BG],(1,0):jet(AB,dip)},(BG,(1,0)))[1,0].reshape(g.shape)
    lin1,_=ricci(lin1G)
    # m=(partial_theta+i csc(theta) partial_phi)/(sqrt(2) r).
    # Its axial part is sufficient to project the odd dipole. With Condon--
    # Shortley/Goldberg conventions, spin +1 Y_10=+sqrt(3/8pi) sin(theta).
    sin=np.sqrt(1-space.u**2)
    Y=np.sqrt(3/(8*np.pi))*sin
    mphi=1j*space.x[:,None]/(np.sqrt(2)*sin[None])
    def axial(field,power):
        return np.dot(2*np.pi*space.w*Y,space.coeff(field*mphi,power))
    R,scalar=ricci(eff)
    rphi=R[:,:,1,3]
    nphi=R[:,:,0,3]-space.f[:,None]*rphi/2
    phi01=axial(rphi,4)/2
    phi12=axial(nphi,3)/2
    hup=dip[:,:,0,3]
    Rrurphi=-space.dr(space.dr(hup))/2+space.dr(hup)/(2*space.r[:,None])
    psi1=axial(Rrurphi-lin1[:,:,1,3]/2,4)
    lin,lin_trace=ricci(linear)
    f=space.f[:,None]
    def nn(t):
        return t[:,:,0,0]-f*t[:,:,1,0]+f*f*t[:,:,1,1]/4
    def ln(t):
        return t[:,:,1,0]-f*t[:,:,1,1]/2
    def avg(field,power):
        return np.dot(space.w,space.coeff(field,power))/2
    ph=avg(nn(R),2)/2
    la=avg(scalar,3)/24
    # In affine outgoing gauge the linear R_ruru=-h_uu,rr / 2. There is
    # no term linear in h_uA,r because the background angular shift vanishes.
    riemann=-space.dr(space.dr(h[:,:,0,0]))/2
    ps=avg(riemann-ln(lin)-lin_trace/6,3)/2
    mass=avg(b2[:,:,0,0],1)/2
    ur=avg(b2[:,:,0,1],2)
    # Mixed (a*b) terms in the shear, news, and second derivatives.
    ca=space.coeff(a,-1)[None]; cb=space.coeff(b,-1)[None]
    C2=(product(ca,cb)+product(cb,ca))[0]
    cc=np.dot(space.w,C2)/2
    s1,s2=rate((1,0)),rate((0,1))
    nn_s=s1*s2*cc
    cdd_s=(s1*s1+s2*s2)*cc/2
    ph_s=-cdd_s/4-nn_s/8
    ri=avg(riemann,3)
    B=cc/16
    eta1=(np.dot(space.w,space.coeff(angular_trace,0))/2)/2
    ps_s=-mass-5*k*B/3
    la_s=-k*B/6
    gauge1=max(abs(space.coeff(b1[i][:,:,1,j],power)).max()
               for i in K1 for j in range(4) for power in (0,1,2))
    gauge2=max(abs(space.coeff(h[:,:,1,j],power)).max()
               for j in range(4) for power in (0,1,2))
    return dict(Phi22=ph,Lambda=la,Psi2_reduced=ps,
                A15_rhs=ph/k-2*la,A15_residual=ps-(ph/k-2*la),
                Phi22_from_shear=ph_s,Phi22_shear_residual=ph-ph_s,
                Rnn2_minus_linear=avg(nn(R-lin),2),scalar3_minus_linear=avg(scalar-lin_trace,3),
                Rln3_minus_linear=avg(ln(R-lin),3),Rln3=avg(ln(R),3),scalar3=avg(scalar,3),
                Rruru3=ri,affine_h_uu1=avg(h[:,:,0,0],1),mass_B=mass,Bondi_h_ur2=ur,
                shear_square=cc,news_square=nn_s,shear_ddot=cdd_s,
                Lambda_from_shear=la_s,Lambda_shear_residual=la-la_s,
                Psi2_from_mass_and_shear=ps_s,Psi2_mass_shear_residual=ps-ps_s,
                affine_R_radius_shift=eta1,
                h1_ar_residual=gauge1,h2_ar_residual=gauge2,
                Phi01_spin1=phi01,Phi12_spin1=phi12,Psi1_spin1=psi1,
                A17_rhs_spin1=2*phi12/k+phi01,
                A17_residual_spin1=psi1-2*phi12/k-phi01,
                Rlm4_minus_linear_spin1=axial(rphi-lin1[:,:,1,3],4),
                Rnm3_minus_linear_spin1=axial(nphi-lin1[:,:,0,3]+space.f[:,None]*lin1[:,:,1,3]/2,3),
                h_um1_spin1=axial(hup,1),h_um2_spin1=axial(hup,2),Rlnlm4_spin1=axial(Rrurphi,4),
                Psi1_from_Bondi_J_spin1=1j*np.sqrt(12*np.pi)*(-3/8)*np.dot(space.w,space.coeff(b2[:,:,0,3],1)))


def main():
    rows=[]; dipoles=[]
    for label,spec in (("main",(.025,64,14,20,15)),("alt",(.029,64,15,20,13)),
                       ("alt2",(.022,60,16,18,15))):
        z=values(LaurentSphere(*spec))
        for key,val in z.items():
            if key.endswith("_spin1"):
                dipoles.append(dict(tag=label,quantity=key[:-6],spin_plus1_Y10_re=val.real,spin_plus1_Y10_im=val.imag))
                continue
            gauge=key in ("h1_ar_residual","h2_ar_residual")
            rows.append(dict(tag=label,quantity=key,angular_max=float(abs(val)) if gauge else "",
                             sphere_average_re="" if gauge else np.real(val),sphere_average_im="" if gauge else np.imag(val),
                             Y00_coefficient_re="" if gauge else np.sqrt(4*np.pi)*np.real(val),
                             Y00_coefficient_im="" if gauge else np.sqrt(4*np.pi)*np.imag(val)))
        assert abs(z["A17_residual_spin1"])<4e-9 and abs(z["Phi01_spin1"])<2e-10
        assert abs(z["h_um1_spin1"])<2e-11 and abs(z["Psi1_spin1"]-z["Psi1_from_Bondi_J_spin1"])<2e-10
        assert abs(z["A15_residual"])<4e-11
        assert abs(z["Psi2_mass_shear_residual"])<6e-12 and abs(z["Phi22_shear_residual"])<8e-12
        assert abs(z["Lambda_shear_residual"])<1e-12 and abs(z["affine_R_radius_shift"]-1/(16*np.pi))<2e-10
        assert max(z["h1_ar_residual"],z["h2_ar_residual"])<1e-9
        print(label,z,flush=True)
    write_rows("neutral_monopole_np_boundary.csv",rows)
    write_rows("neutral_dipole_np_boundary.csv",dipoles)


if __name__=="__main__":
    main()




