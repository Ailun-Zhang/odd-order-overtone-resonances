"""Independent charge and physical outgoing strain checks from the Bondi metric."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
from bondi import LaurentSphere,cubic_asymptotics,sphere,rate,KC,OMEGA
from verify_bondi import write


def check_charges(space,z):
    k=(1,1)
    w=2*np.pi*space.w
    h=z['b2'][k]
    measured_m=np.sum(w*space.coeff(h[:,:,0,0],1))/(8*np.pi)
    # Calibrate the rotation sign on g_u,phi = -2 J sin²(theta)/r.
    # For the polar mirror pair the order-ab shear self-correction in the
    # rotation charge has zero phi projection. Check its integrand explicitly.
    shear={}
    div={}
    for kk in ((1,0),(0,1)):
        C=space.coeff(z['b1'][kk][:,:,2:,2:],-1)
        shear[kk]=C
        m=2*(kk[0]-kk[1])
        # Divergence D_B C^{AB}=-mu D^A(Y_2m)/2 times the even shear.
        y=sphere(2,m)(space.u)
        dcov=np.stack(np.broadcast_arrays(y[1],y[2]),axis=1)
        div[kk]=-2*np.einsum('xab,xb->xa',space.inv_omega,dcov)/np.sqrt(6)
    bilinear=sum(np.einsum('xa,xa->x',shear[a][:,1],div[b])
                 for a,b in [((1,0),(0,1)),((0,1),(1,0))])
    measured_j=-3*np.sum(w*space.coeff(h[:,:,0,3],1))/(16*np.pi)
    gamma=-OMEGA.imag
    expected_m=abs(OMEGA)**2/(16*np.pi*gamma)
    expected_j=OMEGA.real/(8*np.pi*gamma)
    return measured_m,expected_m,measured_j,expected_j,max(abs(bilinear))


def direct_strain(space,z,master_in_bondi):
    # Free outgoing integration constant is specified in Bondi-master units.
    # Solve the raw Zerilli equation asymptotically, reconstruct the actual
    # h3_L=2,m=2 with the cubic stress, then pull back the whole metric.
    k=rate(KC); x=space.x; f=space.f; r=space.r
    n=2; lam=6; cap=4+6*x
    v=2*f*x*x*(12+12*x+18*x*x+9*x**3)/(2+3*x)**2
    ws=lambda v:space.dr(v)-k*v/f
    def wave(p):
        d=f*space.dr(p)
        return f*space.dr(d)-2*k*d-v*p
    raw=np.zeros_like(x)
    for j in range(-3,8):
        if j==0:
            raw+=master_in_bondi-space.coeff(z['shift'])
        else:
            raw+=x**j*space.coeff(z['raw']-wave(raw),j+1)/(2*k*j)
    q=z['raw_q']
    coef=(n*(n+1)*r*r+3*n*r+6)/(r*r*(n*r+3))
    K=coef*raw+f*ws(raw)-4*r*r*f*f*q['Qtt']/(lam*cap)
    hrr=r*ws(K)/f+cap*(lam*raw/(2*r)-K)/(2*f*f)
    htr=k*(r*K-cap*raw/2)/f-2*r*r*q['Qtr']/lam
    htt=f*(q['Qsharp']+f*hrr)
    Y=sphere(2,2)(space.u)[0]
    h=np.zeros_like(space.g0())
    h[:,:,0,0]=htt[:,None]*Y
    h[:,:,0,1]=h[:,:,1,0]=(htr+htt/f)[:,None]*Y
    h[:,:,1,1]=(hrr+2*htr/f+htt/f**2)[:,None]*Y
    h[:,:,2:,2:]=(r*r*K)[:,None,None,None]*Y[:,None,None]*space.omega
    # Cubic determinant target. Tr(B1^3)=0 for a two dimensional traceless
    # B1, including the entire real linear combination of the two harmonics.
    trace=0
    for a,b in [((1,0),(1,1)),((0,1),(2,0))]:
        ha=z['b1'][a][:,:,2:,2:];hb=z['b2'][b][:,:,2:,2:]
        trace+=np.einsum('xab,nxbc,xcd,nxda->nx',space.inv_omega,ha,space.inv_omega,hb)
    trace/=r[:,None]**2
    _,hB=space.to_bondi(h+z['j3'],k,2,trace)
    # Independent physical measurement: the transverse-traceless angular
    # metric directly determines the spherical strain, with no master formula.
    C=space.coeff(hB[:,:,2:,2:],-1)
    y=sphere(2,2)(space.u)
    t=np.empty_like(space.omega,dtype=complex)
    t[:,0,0],t[:,0,1],t[:,1,0],t[:,1,1]=y[5],y[6],y[6],y[7]
    ce=np.sum(2*np.pi*space.w*np.einsum('xab,xbc,xcd,xda->x',space.inv_omega,C,
                                         space.inv_omega,t.conj()))/12
    return ce,master_in_bondi+z['contact']


def main():
    output=[]
    for spc in [(.028,48,13),(.025,52,14),(.027,48,15),(.023,48,14),(.027,56,16)]:
        space=LaurentSphere(*spc,18,13)
        z=cubic_asymptotics(space,True,True)
        mm,em,jj,ej,shear=check_charges(space,z)
        values=[('charge_M_ab',mm,em),('charge_Jz_ab',jj,ej),('C_phiA_divC_ab',shear,0)]
        for i,a0 in enumerate((0.,.13-.07j)):
            ce,expect=direct_strain(space,z,a0)
            values.append((f'direct_cubic_Bondi_shear_{i}',ce,expect))
        for name,value,pred in values:
            output.append(dict(test=name,circle=spc[0],radial_order=spc[1],angular_order=spc[2],
                               measured_re=np.real(value),measured_im=np.imag(value),
                               predicted_re=np.real(pred),predicted_im=np.imag(pred),
                               abs_error=abs(value-pred),
                               status=("underresolved_angle_control" if spc[2]<14 and name.startswith("direct_") else "resolved")))
    write('einstein_bondi_charge_strain.csv',output)
    for row in output:
        print(row['test'],row['circle'],row['measured_re'],row['measured_im'],row['abs_error'])
    assert max(row['abs_error'] for row in output if row['status']=='resolved')<2e-6
    assert min(row['abs_error'] for row in output if row['status']=='underresolved_angle_control')>.1


if __name__=='__main__':
    main()

