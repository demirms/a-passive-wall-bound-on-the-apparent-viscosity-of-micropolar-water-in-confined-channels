"""Equivalent (flow-rate) slip length of the spin-slip wall BC3 and the zero-couple wall BC4, slit and tube.
Output: equivalent_slip_bc3_bc4_output.txt

Tube (paper, Eqs. (17)-(19)): nu_R = s G R/2, D = 1 + kappa e + 4 kappa (s - e) J, e = 1/(2 mu + kappa),
J = I2(q)/(q I1(q)), q = lam R, X = q I0/I1 - 1. BC3: s = e (X - 1) l_s/(R + l_s (X - beta/gamma)); BC4: l_s -> oo.
A Navier slip length b gives mu_app/(mu + kappa/2) = (1 + 4 b/R)^-1 in the tube (slit, half-gap h: (1 + 3 b/h)^-1).
Slit formulas: check_bc4_slip_order.py (S3, S4). Water: eta0, eta_r, zeta0 + zeta_r of Table 1.
"""
import os
import sympy as sp
from scipy.special import ive

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []


def P(s=""):
    print(s, flush=True)
    OUT.append(s)


# ---- symbolic large-radius expansion (eps = 1/q; asymptotic series of I0/I1, exponentially small terms dropped)
mu, k, L, b, eps = sp.symbols("mu kappa L beta_over_gamma epsilon")
r = 1 + eps / 2 + sp.Rational(3, 8) * eps ** 2 + sp.Rational(3, 8) * eps ** 3     # I0/I1
J = eps * (r - 2 * eps)
X = r / eps - 1
e = 1 / (2 * mu + k)
s_bc = {"BC1": sp.Integer(0),
        "BC3": e * (X - 1) * L / (1 / eps + L * (X - b)),       # R lam = q = 1/eps, l_s lam = L
        "BC4": e * (X - 1) / (X - b)}
P("1. Tube, symbolic: (mu + kappa/2)/mu_app = 1 + c1 eps + c2 eps^2, eps = 1/(lam R); b lam = c1/4")
c = {}
for name, s in s_bc.items():
    inv = (mu + k / 2) / (mu + k) * (1 + k * e + 4 * k * (s - e) * J)
    ser = sp.series(inv, eps, 0, 3).removeO()
    c[name] = [sp.factor(sp.simplify(ser.coeff(eps, n))) for n in (0, 1, 2)]
    assert sp.simplify(c[name][0] - 1) == 0
    P(f"   {name}: c1 = {c[name][1]};   c2 = {c[name][2]}")
b1 = -k / (2 * (mu + k))
assert sp.simplify(c["BC1"][1] / 4 - b1) == 0
assert sp.simplify(c["BC3"][1] / 4 - b1 / (1 + L)) == 0
assert c["BC4"][1] == 0
P("   b_BC1 lam = -kappa/(2 (mu + kappa)) (Eq. 18); b_BC3 = b_BC1/(1 + lam l_s), independent of beta (same as the slit, S4);")
P("   b_BC4 = 0 at first order; its c2 carries the factor (1 - beta/gamma) and vanishes for beta = gamma.")

# ---- water
T1 = {284: (0.92, 0.17, 3.0, 2.286), 289: (0.83, 0.17, 2.7, 2.187), 293: (0.76, 0.17, 2.6, 2.163), 299: (0.70, 0.17, 2.1, 1.959)}
P("\n2. Water, first-order equivalent slip length (nm), slit and tube alike")
P(f"   {'T (K)':>5s} {'1/lam nm':>8s} {'BC1':>7s} {'BC3 0.1':>8s} {'BC3 1':>7s} {'BC3 10':>7s} {'BC4':>4s}")
W = {}
for T, (e0, er, g, ilam) in T1.items():
    kk, mm = 2 * er, e0 - er
    lam = (kk * (2 * mm + kk) / (g * (mm + kk))) ** 0.5
    assert abs(1 / lam - ilam) < 6e-4
    b0 = -er / ((e0 + er) * lam)
    W[T] = (mm, kk, lam, b0)
    P(f"   {T:5d} {1 / lam:8.3f} {b0:7.3f} {b0 / 1.1:8.3f} {b0 / 2:7.3f} {b0 / 11:7.3f} {0:4d}")


def inv_tube(mm, kk, q, L_, bg, wall):
    ee = 1 / (2 * mm + kk)
    r_ = ive(0, q) / ive(1, q)
    J_ = ive(2, q) / (q * ive(1, q))
    X_ = q * r_ - 1
    s = 0.0 if wall == "BC1" else ee * (X_ - 1) / (X_ - bg) if wall == "BC4" else ee * (X_ - 1) * L_ / (q + L_ * (X_ - bg))
    return (mm + kk / 2) / (mm + kk) * (1 + kk * ee + 4 * kk * (s - ee) * J_)


def inv_slit(mm, kk, q, L_, wall):
    """q = lam h; exact inverse ratios of check_bc4_slip_order.py (S2-S4), T = tanh q."""
    import math
    T, ep = math.tanh(q), 1 / q
    if wall == "BC1":
        ratio = 2 * T * (kk + mm) / (3 * T * ep ** 2 * kk + 2 * T * (kk + mm) - 3 * ep * kk)
    elif wall == "BC3":
        ratio = 2 * (L_ + T) * (kk + mm) / (3 * L_ * T * ep ** 3 * kk + 2 * (L_ + T) * (kk + mm) + 3 * ep ** 2 * kk * (T - L_) - 3 * ep * kk)
    else:
        ratio = 2 * (kk + mm) / (3 * T * ep ** 3 * kk - 3 * ep ** 2 * kk + 2 * kk + 2 * mm)
    return 1 / ratio


P("\n3. Exact equivalent slip length of the finite channel, b = R (inv - 1)/4 (tube), h (inv - 1)/3 (slit);")
P("   deviation from the first-order value in nm, largest |deviation| over 284, 289, 293, 299 K (tube: over beta/gamma = -0.5, 0, 0.5)")
P(f"   {'geom':5s} {'wall':10s} " + " ".join(f"{f'q={q}':>9s}" for q in (20, 50, 100, 200, 400)))
for geom in ("tube", "slit"):
    for wall, L_ in (("BC1", 0), ("BC3", 0.1), ("BC3", 1), ("BC3", 10), ("BC4", 0)):
        cells = []
        for q in (20, 50, 100, 200, 400):
            d = 0.0
            for T, (mm, kk, lam, b0) in W.items():
                bb = b0 / (1 + L_) if wall == "BC3" else (0.0 if wall == "BC4" else b0)
                for bg in (-0.5, 0.0, 0.5):
                    bex = (q / lam) * ((inv_tube(mm, kk, q, L_, bg, wall) - 1) / 4 if geom == "tube"
                                       else (inv_slit(mm, kk, q, L_, wall) - 1) / 3)
                    d = max(d, abs(bex - bb))
            cells.append(d)
        P(f"   {geom:5s} {wall + (f' L={L_}' if wall == 'BC3' else ''):10s} " + " ".join(f"{x:9.5f}" for x in cells))
        if wall == "BC4":
            assert all(cells[i + 1] < cells[i] for i in range(4))
            P(f"         BC4 ratio of successive deviations (q doubled from 50): {cells[2] / cells[1]:.3f} {cells[3] / cells[2]:.3f} {cells[4] / cells[3]:.3f} "
              "(-> 0.5: b_eff ~ 1/q, i.e. the correction of mu_app is of order q^-2)")
P("   q = lam R (tube) or lam h (slit); q = 20 is a radius or half-gap of 39-46 nm for water.")

with open(os.path.join(HERE, "equivalent_slip_bc3_bc4_output.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
