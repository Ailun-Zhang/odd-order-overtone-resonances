# P5: eps^2 K_refl = (p/8pi)(Re b0 + R Im b0), R from the 4D mouth computation (argument), |b0| from ladder/r8
import sys, mpmath as mp
mp.mp.dps = 30
delta = mp.mpf('2.05092896617799'); p = mp.mpf(1)/2 - 1j*delta
B = mp.mpf('4.86378036000e-6'); Kfroz = mp.mpf('0.0057148')
R = mp.mpf(sys.argv[1]) if len(sys.argv) > 1 else -2*delta
pref = p/(8*mp.pi)
amp = abs(pref)*B*mp.sqrt(1 + R**2)
print('R =', mp.nstr(R, 12), '  (-2 delta =', mp.nstr(-2*delta, 12), ')')
print('p/8pi =', mp.nstr(pref, 10), '  |p/8pi| =', mp.nstr(abs(pref), 10))
print('eps^2 K_refl = (p/8pi)|b0| sqrt(1+R^2) cos(phi_b - atan R),  phi_b = -2 delta log eps + const')
print('max |eps^2 K_refl| over a cycle =', mp.nstr(amp, 8), '  ratio to 0.0057148 =', mp.nstr(amp/Kfroz, 8), '  period in log eps =', mp.nstr(mp.pi/delta, 10))
