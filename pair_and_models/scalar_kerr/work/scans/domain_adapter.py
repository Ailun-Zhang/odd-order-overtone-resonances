"""Adapter giving the independent full-Kerr multidomain model the scan API."""
from __future__ import annotations

import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"work"/"matching"))
from deep_multidomain import Domain
from deep_cf import get_offsets
import numpy as np


class ScanDomain:
    """Use independent Leaver centers for the scan and a multidomain regular solve."""
    radial_coordinate = "multidomain_p"
    spectral_center_method = "multidomain_interface_jump"

    def __init__(self,a,N,m):
        eps=math.sqrt((1-a)*(1+a))
        self.domain=Domain(eps,m,N)
        offs=np.array(get_offsets(a,m))
        self.poles=m/2+eps*offs
        self.offsets=offs
        # nu=(omega-m*Omega_H)/kappa with stable near-synchronous arithmetic.
        self.nu=2*(1+eps)*offs + m*(1+eps/(1+a))
        self.nu_c=2*self.nu[0]-self.nu[0].conjugate()
        self.omega_c=2*self.poles[0]-self.poles[0].conjugate()
        self.physical_delta=self.domain.kappa*(self.nu_c-self.nu[1])
        # Independent parent and target root solves, interface traces and source.
        refs=self.domain.compute()
        self.measured={n:complex(refs[f"nu{n}_re"],refs[f"nu{n}_im"]) for n in (0,1)}

    def spectral_root(self,n):
        if n not in self.measured:
            self.measured[n]=self.domain.center(self.nu[n]+.002-.001j)
        return self.poles[n]+self.domain.kappa*(self.measured[n]-self.nu[n])

    def z(self,omega,vertex="phi3"):
        nu=self.nu_c if omega==self.omega_c else self.nu[1]+(omega-self.poles[1])/self.domain.kappa
        lhs,rhs=self.domain.forced(nu,derivative=vertex=="derivative")
        return lhs/rhs

