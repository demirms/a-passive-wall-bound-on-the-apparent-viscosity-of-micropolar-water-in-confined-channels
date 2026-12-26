"""Worked tube example: water at 299 K, R = 40 nm, walls BC1, BC3 (l_s = 2 nm) and BC4.

Closed form of the tube; flow rate, dissipation and wall power are evaluated separately, each from its own definition.
Units mPa s, nm; G = 1. Output: check_tube_worked_example_output.txt
"""
import math
import os
from scipy.integrate import quad
from scipy.special import iv

e0, er, ga, R, ls = 0.70, 0.17, 2.1, 40.0, 2.0
mu, k = e0 - er, 2*er
lam = math.sqrt(k*(2*mu + k)/(ga*(mu + k)))
q = lam*R
J = iv(2, q)/(q*iv(1, q))
X = 1 + q*q*J
e = 1/(2*mu + k)
out = [f"q = {q:.4f}, X = {X:.4f}, J = {J:.5f}"]


def integ(f):
    return 2*math.pi*quad(lambda r: r*f(r), 0, R, epsabs=1e-13, epsrel=1e-13, limit=200)[0]


def fields(s):
    C = R/(2*iv(1, q))*(s - e)
    nu = lambda r: 0.5*e*r + C*iv(1, lam*r)
    dnu = lambda r: 0.5*e + C*lam*(iv(0, lam*r) - (iv(1, lam*r)/(lam*r) if r > 0 else 0.5))
    dw = lambda r: -(r/2 + k*nu(r))/(mu + k)
    return nu, dnu, dw


def energy(f):
    nu, dnu, dw = f
    return integ(lambda r: (mu + k/2)*dw(r)**2 + 2*k*(dw(r)/2 + nu(r))**2
                 + ga*(dnu(r)**2 + ((nu(r)/r)**2 if r > 0 else 0.0)))


def flow(f):
    return integ(lambda r: -0.5*r*f[2](r))


S = {"BC1": 0.0, "BC3": e*(X - 1)*ls/(R + ls*X), "BC4": e*(X - 1)/X}
F = {n: fields(s) for n, s in S.items()}
Q = {n: flow(f) for n, f in F.items()}
for n, f in F.items():
    E, Pi = energy(f), 2*math.pi*R*f[0](R)*ga*f[1](R)
    D = 1 + k*e + 4*k*(S[n] - e)*J
    out.append(f"{n}: D = {D:.4f}, mu_app/eta0 closed form {(mu+k)/D/e0:.6f}, from Q {math.pi*R**4/8/Q[n]/e0:.6f}; "
               f"E/GQ = {E/Q[n]:.6f}, Pi/GQ = {Pi/Q[n]:.6f}, eps_E = {abs(E-Q[n]-Pi)/(abs(E)+Q[n]+abs(Pi)):.1e}")
    if n == "BC3":
        Pi3 = Pi
d = lambda a, b: tuple((lambda r, i=i: F[a][i](r) - F[b][i](r)) for i in range(3))
E1, E4 = energy(d("BC3", "BC1")), energy(d("BC3", "BC4"))
g = Q["BC3"]
out.append(f"BC3 against BC1: (Q-Q1)/Q = {(g-Q['BC1'])/g:.6f}, E[f-f1]/GQ = {E1/g:.6f}, residual {(g-Q['BC1']-E1+Pi3)/g:.1e}")
out.append(f"BC3 against BC4: (Q4-Q)/Q = {(Q['BC4']-g)/g:.6f}, E[f-f4]/GQ = {E4/g:.6f}, residual {(Q['BC4']-g-E4+Pi3)/g:.1e}")
print("\n".join(out))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_tube_worked_example_output.txt"), "w").write("\n".join(out) + "\n")
