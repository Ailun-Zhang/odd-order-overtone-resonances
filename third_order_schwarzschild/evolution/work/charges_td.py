"""Integrate the driven areal monopole, axial dipole and Bondi fluxes in time."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from threadpoolctl import threadpool_limits
from evolution_td import RWZGrid,W220
from measure_cubic import DATA,write


def main():
    with (DATA/"cubic_td_lowmode_residuals.csv").open() as f:
        rows=list(csv.DictReader(f))
    gamma=-W220.imag
    rate=-2*gamma
    grid=RWZGrid(64)
    parent=grid.parent()
    t=.1*np.arange(2501)
    h,news=grid.evolve(t,(parent,-1j*W220*parent),velocity=True)
    power=CubicSpline(t,abs(h)**2)
    energy=CubicSpline(t,abs(news)**2/(8*np.pi))
    spin=CubicSpline(t,-np.imag(h.conjugate()*news)/(4*np.pi))
    out=[]
    for r in sorted({float(i["r"]) for i in rows}):
        coeff={i["projection"]:complex(float(i["forcing_re"]),float(i["forcing_im"]))
               for i in rows if float(i["r"])==r}
        f=1-2/r
        rr=-r*coeff["Qtr"]/f
        pr=coeff["Pr"]
        def rhs(time,x):
            a=power(time)
            return [rr*a,r*(coeff["Qrr"]*a+f*f*x[0]/r**2)/(2*f),
                    x[3],pr*a,-energy(time),-spin(time)]
        sol=solve_ivp(rhs,(t[-1],0),np.zeros(6,complex),t_eval=[0.],
                      method="DOP853",rtol=8e-13,atol=2e-16,max_step=.4)
        if not sol.success:raise ArithmeticError(sol.message)
        exact=[rr/rate,r*(coeff["Qrr"]+f*f*(rr/rate)/r**2)/(2*f*rate),
               pr/rate**2,pr/rate,abs(W220)**2/(16*np.pi*gamma),
               W220.real/(8*np.pi*gamma)]
        for key,v,ref in zip(("h_rr_00","h_tr_00","h_r_10","dt_h_r_10",
                              "Bondi_mass","Bondi_Jz"),sol.y[:,-1],exact):
            out.append(dict(r=r,quantity=key,value_re=v.real,value_im=v.imag,
                            analytic_re=ref.real,analytic_im=ref.imag,abs_error=abs(v-ref)))
    write("charges_td.csv",out)


if __name__=="__main__":
    with threadpool_limits(1):main()
