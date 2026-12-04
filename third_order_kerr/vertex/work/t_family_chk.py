import numpy as np, kerr_np as KN, third as T3, indep as ID
from t_family import deriv_funcs, field
from common import coeff_array
fn = deriv_funcs(0.0, [(1, 0), (0, 1), (1, 1), (2, 0)])
K = KN.Kerr(0.0, 3.3, 1.1, 6)
g = {pq: field(K, fn[pq]) for pq in fn}
a1 = coeff_array(ID.einstein1(K, g[(1, 1)]), 4); a2 = coeff_array(T3.einstein2(K, g[(1, 0)], g[(0, 1)]), 4)
ref = coeff_array(T3.einstein2(K, g[(1, 0)], g[(1, 0)]), 4)
print("chi=0: max|G'[g11]| = %.2e, max|G''[g10,g01]| = %.2e   (scale: max|G''[g10,g10]| = %.2e)" % (np.abs(a1).max(), np.abs(a2).max(), np.abs(ref).max()))
