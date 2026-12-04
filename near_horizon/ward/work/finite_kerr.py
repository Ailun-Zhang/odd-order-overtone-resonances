"""Two finite-spin checks without the localized Xi or a parent correction.

Apply the linearized Einstein operator of the exact pulled-back Kerr metric
to the specified clock test field, and form its radial K_+ current with the
exact density and inverse metric. K_+ is a test vector at finite spin. Also
compute the teleological area-flux factor directly from the full Kerr pole.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
from fields import coordinates, kerr, data, matrix
from spectrum import constants
from curvature import einstein

HERE = Path(__file__).resolve().parent


def clock(eps, radius, order, eta):
    nodes, weights = roots_legendre(order)
    x,u,st = coordinates(radius,nodes)
    bg = data(kerr(x,u,st,eps,eta),0,0,order)
    c = data(matrix(lambda i,j:(1+u*u)*int(i==j==0)),-1,0,order)
    result = einstein(bg,c)
    inverse = np.linalg.inv(bg[0])
    measure = np.sqrt(-np.linalg.det(bg[0]))/np.sqrt(1-nodes**2)
    current = np.einsum('na,nab,b->n',inverse[:,1],result[1],[1.,-radius-1,0.,2.])
    return (2*np.pi*weights@(measure*current)).real


if __name__ == '__main__':
    eta = constants()[3]
    with (HERE/'finite_kerr.csv').open('w',newline='') as file:
        out = csv.writer(file)
        out.writerow(['x','eps','Phi_K_Eclock_over_eps','difference_from_minus4pi','quadrature_change'])
        for radius in (2.,6.):
            for eps in (.02,.01,.005,.0025,.00125):
                low = clock(eps,radius,28,eta)/eps
                val = clock(eps,radius,40,eta)/eps
                out.writerow((radius,eps,val,val+4*np.pi,abs(low-val)))
                print('clock',radius,eps,val,'error',val+4*np.pi, 'quadrature',abs(val-low))
    # Per unit U_H, F_gen/kap^2=|s|^2. The first-law/Raychaudhuri
    # area-flux factor multiplying F_gen is kap/(kap+2 gamma).
    with (HERE/'spectrum.csv').open() as f:
        for row in csv.DictReader(f):
            if int(row['n']) == 0:
                s = complex(float(row['s_re']),float(row['s_im']))
                print('horizon',row['eps'],'Fgen/(U kap^2)',abs(s)**2,
                      'Raychaudhuri factor',1/(1+2*s.real))
