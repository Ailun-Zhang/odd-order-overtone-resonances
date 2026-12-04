"""Check the unexpanded JT, Maxwell, and two scalar equations at finite amplitude."""
import csv
from pathlib import Path

import mpmath as mp


mp.mp.dps = 55
root = Path(__file__).resolve().parents[1]
delta = mp.mpf("2.05092896617799")
e = mp.mpf(3)
q = mp.mpf("1.1")
gf2 = mp.mpf("0.3")
g3 = mp.mpf("0.7")
my2 = mp.mpf(3)
phi_s = mp.mpf(2)
eight_pi_g = mp.mpf(1)
p = mp.mpf("0.5") - 1j * delta
a = p - 1j * e
mu2 = e**2 - abs(p)**2
beta = 2 * gf2 * q**2


def fields(t, x, amplitude):
    z = x + 1
    h = amplitude**2 * mp.exp(-t)
    density = h / z
    wave = amplitude * mp.exp(-(p + 1j * e) * t) * z ** (-a)
    log = mp.log(z / 2)
    electric = (e * (x - 1) + h * beta * (delta * (x - 1) - (delta + e) * log)) / q
    dilaton = (phi_s * x + eight_pi_g * (e / q)**2 / (2 * gf2)
               + eight_pi_g * (2 * e * delta * h - abs(a)**2 * density))
    em_correction = 1j * beta * ((delta + e) * log + delta - e + (delta + e) / (2*a))
    psi = wave * (1 + h * em_correction - g3**2 * density / (2 * p * my2))
    return psi, -g3 * density / my2, electric, dilaton


def residuals(t, x, amplitude):
    def field(i):
        return lambda u, r: fields(u, r, amplitude)[i]

    psi, neutral, potential, phi = map(field, range(4))
    f = x*x - 1
    metric = mp.matrix([[-f, 1], [1, 0]])
    inv = mp.matrix([[0, 1], [1, f]])

    def derivative(fun, dt, dx):
        return mp.diff(fun, (t, x), (dt, dx))

    psi0, y0, electric0, phi0 = fields(t, x, amplitude)
    dpsi = mp.matrix([derivative(psi, 1, 0) - 1j*q*electric0*psi0,
                      derivative(psi, 0, 1)])
    dy = mp.matrix([derivative(neutral, 1, 0), derivative(neutral, 0, 1)])
    strength = derivative(potential, 0, 1)
    potential_energy = mu2 * abs(psi0)**2 + my2*y0*y0/2 + g3*y0*abs(psi0)**2
    pressure = ((dpsi.H * inv * dpsi)[0].real + (dy.T * inv * dy)[0]/2
                + potential_energy + strength**2/(2*gf2))
    stress = mp.matrix(2, 2)
    for i in range(2):
        for j in range(2):
            stress[i, j] = (2*(dpsi[i].conjugate()*dpsi[j]).real + dy[i]*dy[j]
                            - metric[i, j]*pressure)

    phi_t = derivative(phi, 1, 0)
    phi_x = derivative(phi, 0, 1)
    hess = mp.matrix([[derivative(phi, 2, 0) - x*phi_t - x*f*phi_x,
                       derivative(phi, 1, 1) + x*phi_x],
                      [derivative(phi, 1, 1) + x*phi_x, derivative(phi, 0, 2)]])
    box_phi = 2*hess[0, 1] + f*hess[1, 1]
    jt = metric*(box_phi - phi0) - hess - eight_pi_g*stress
    current = inv * mp.matrix([-2*q*(psi0.conjugate()*v).imag for v in dpsi])
    maxwell = (mp.matrix([-derivative(potential, 0, 2), derivative(potential, 1, 1)])
               / gf2 - current)

    def box(fun):
        return 2*derivative(fun, 1, 1) + f*derivative(fun, 0, 2) + 2*x*derivative(fun, 0, 1)

    kg = (box(psi) - 2j*q*electric0*dpsi[1] - 1j*q*strength*psi0
          - (mu2+g3*y0)*psi0)
    singlet = box(neutral) - my2*y0 - g3*abs(psi0)**2
    return [max(abs(v) for v in jt), max(abs(v) for v in maxwell),
            abs(kg), abs(singlet)]


samples = [(mp.mpf(t), mp.mpf(x)) for t, x in
           [("0.2", "1"), ("1", "2.7"), ("0.7", "19")]]
rows = []
last = None
for amplitude in map(mp.mpf, ["0.02", "0.01", "0.005", "0.0025"]):
    norms = list(map(max, zip(*(residuals(t, x, amplitude) for t, x in samples))))
    orders = [mp.log(old/new, 2) for old, new in zip(last, norms)] if last else []
    rows.append([str(amplitude)] + [mp.nstr(v, 16) for v in norms+orders] + [""]*(4-len(orders)))
    if last:
        assert all(abs(got-want)<mp.mpf("0.015") for got, want in zip(orders, (4,4,5,4)))
    last = norms

out = root/"data"/"charged_checks.csv"
names = ["jt", "maxwell", "charged_kg", "singlet"]
with out.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["amplitude"] + [f"max_abs_{n}" for n in names] + [f"order_{n}" for n in names])
    writer.writerows(rows)
print("Finest halving orders (JT, Maxwell, charged KG, singlet):", *rows[-1][-4:])
