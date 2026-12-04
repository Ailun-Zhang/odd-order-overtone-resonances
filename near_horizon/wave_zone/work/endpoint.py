"""Slowly varying gauge generator, recoil sideband and near-resonant detuning.
These are charges and an explicit kinematic waveform term, not a cubic solve.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from parent import HERE,np,smooth,constants
from charges_modes import angular

def main():
    *_,delta,eta,_=constants()
    with (HERE/"endpoint.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow("eps qminus1_over_e2 absD_over_k_e2 e2_absz_kin absK_kin advanced_int_dalpha advanced_fraction_r_to_1overkp Jminus2M".split())
        for e in (.01,.00316227766,.001,.000316227766,.0001,.0000316227766,.00001):
            a=np.sqrt(1-e*e);k=e/(2*(1+e));kp=k*(1+e*eta)
            s0=smooth(e,0,21,14,delta,eta)[0];s1=smooth(e,1,21,14,delta,eta)[0]
            w=a/(1+e)-1j*k*s0;sig=-2*w.imag
            d_k=-1j*(2*s0+s0.conjugate()-s1)
            Q=abs(w)**2/(16*np.pi*sig)
            mu=angular(-2,2,2,a*w,22)[1][1]
            zkin=abs(w)*Q*mu**2/sig
            def adv(r):
                z=r-1
                rs=r+2*np.log(z+e)+(1+e)*np.log1p(-2*e/(z+e))/e
                return np.exp(-2*kp*rs)
            out.writerow((e,(sig/kp-1)/e**2,abs(d_k)/e**2,e**2*zkin,
                     abs(d_k)*zkin,-adv(2.),(adv(2)-adv(1/kp))/adv(2.),
                     2*Q*(w.real/abs(w)**2-1)))

if __name__=="__main__": main()
