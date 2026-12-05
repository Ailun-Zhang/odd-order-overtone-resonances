"""Exact angular factors, the scalar primary-pole numerator, and the reflection-floor period."""
import mpmath as mp
from sympy.physics.wigner import clebsch_gordan

if __name__=='__main__':
    mp.mp.dps=50
    print('Clebsch–Gordan coefficients, (22,22)->44, (44,4-4)->00, (00,20)->20:',
          clebsch_gordan(2,2,4,2,2,4),clebsch_gordan(4,4,0,4,-4,0),clebsch_gordan(0,2,2,0,0,0))
    h=mp.mpc('.5','-.945958469179');w=h+1
    print('Scalar primary-pole numerator B(1-w-im,2w-1):',mp.nstr(mp.beta(1-w-2j,2*w-1),15))
    print('Complex reflection period pi/delta, gravitational (2,2):',mp.nstr(mp.pi/mp.mpf('2.05092896618'),15))
