"""Parameter-dependent estimate of the electroviscous effect in the water data sets.

Newtonian fluid, slit (half-height a) or circular tube (radius a), symmetric 1:1
electrolyte, uniform wall potential zeta, no slip.  With y = e|psi|/kT and lengths
scaled by a, the nonlinear Poisson-Boltzmann equation is
    lap(y) = K^2 sinh(y),   y(wall) = e|zeta|/kT,   K = a/lambda_D.
Flow rate Q and current I are linear in the pressure gradient G and axial field E:
    Q = L11 G + L12 E,   I = L12 G + L22 E,
    L12 = (eps/eta) int(psi - zeta) dA,
    L22 = (eps^2/eta) int|grad psi|^2 dA + int sigma dA + K_s * perimeter,
    sigma = (n0 e^2/kT) (D_ct exp(y) + D_co exp(-y)),
where K_s is the surface (Stern-layer) conductance.  Zero net current gives
    E/G = -L12/L22,   mu_app/eta = 1/(1 - L12^2/(L11 L22)).
zeta, lambda_D, K_s and the ions are ASSUMED parameters: the results are estimates
over a stated range, not upper bounds.  Squares are replaced by a tube of equal D_h.

Run: py electroviscous_estimate.py   (writes electroviscous_estimate_output.txt)
"""
import csv, os, sys, time
import numpy as np
from scipy.linalg import solve_banded
from scipy.integrate import solve_bvp

HERE = os.path.dirname(os.path.abspath(__file__))
KB, QE, EPS0, NA = 1.380649e-23, 1.602176634e-19, 8.8541878128e-12, 6.02214076e23
T0, ETA0, EPSR0 = 298.15, 0.890e-3, 78.4
# limiting diffusion coefficients at 25 C, m^2/s (standard handbook values)
D = dict(H=9.31e-9, HCO3=1.185e-9, K=1.957e-9, Na=1.334e-9, Cl=2.032e-9)
IONS = {'H+/HCO3-': ('H', 'HCO3'), 'K+/Cl-': ('K', 'Cl'), 'Na+/Cl-': ('Na', 'Cl')}
BOUND = 1.243                      # 1 + eta_r/eta_0 at 299 K (Table 1)
ZETA = np.array([25, 50, 75, 100, 125, 150, 175, 200.])               # mV
LAMD = np.array([3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300.])      # nm
KS = [0.0, 1e-9, 1e-8]             # S (order 1e-9 to 1e-8 S quoted in Ref. [7], p. 844)
out = []


def p(*a):
    s = ' '.join(str(x) for x in a)
    print(s); out.append(s)


def pb(K, yw, geom, N=300):
    """Finite-volume Newton solution of PB; returns S, Grad, C+ , C- (area integrals)."""
    m = 0 if geom == 'slit' else 1
    h1 = min(1.0 / N, 0.02 / (K * np.cosh(yw / 2) + 1e-30))   # wall spacing
    b = 1e-6                                                  # exponential clustering
    if h1 < 0.99 / N:
        lo, hi = 1e-6, 40.0
        for _ in range(80):
            b = 0.5 * (lo + hi)
            if np.expm1(b / 300) / np.expm1(b) > h1 * N / 300: lo = b
            else: hi = b
    s = np.linspace(0, 1, N + 1)
    x = 1 - (np.expm1(b * s) / np.expm1(b))[::-1]
    x[0], x[-1] = 0.0, 1.0
    xm = 0.5 * (x[1:] + x[:-1]); dx = np.diff(x)
    g = xm**m / dx
    e = np.concatenate(([0.0], xm, [1.0]))
    vol = np.diff(e**(m + 1)) / (m + 1)
    y = np.full(N + 1, yw)
    for _ in range(100):
        F = np.zeros(N + 1)
        fl = g * np.diff(y)
        F[:-1] += fl; F[1:] -= fl
        F -= vol * K**2 * np.sinh(y); F[-1] = 0.0
        A = np.zeros((3, N + 1))
        A[1, :-1] -= g; A[1, 1:] -= g
        A[0, 1:] = g; A[2, :-1] = g
        A[1] -= vol * K**2 * np.cosh(y)
        A[1, -1] = 1.0; A[2, -2] = 0.0
        dy = solve_banded((1, 1), A, -F)
        y += dy
        if np.max(np.abs(dy)) < 1e-11: break
    else:
        raise RuntimeError('Newton did not converge')
    S = np.sum(vol * (yw - y))
    Gr = np.sum(g * np.diff(y)**2)
    return S, Gr, np.sum(vol * np.exp(y)), np.sum(vol * np.exp(-y))


def ratio(sol, K, a, geom, ions, Ks, T=T0, eta=ETA0, epsr=EPSR0, scaleD=1.0, M=None):
    S, Gr, Cp, Cm = sol
    eps, VT = epsr * EPS0, KB * T / QE
    f = eta * scaleD / (eps * VT**2)
    mct, mco = D[IONS[ions][0]] * f, D[IONS[ions][1]] * f
    if M is None: M = 1 / 3 if geom == 'slit' else 1 / 16
    den = Gr + 0.5 * K**2 * (mct * Cp + mco * Cm) + Ks * a * eta / (eps * VT)**2
    return 1 / (1 - S**2 / (M * den))


def square(K, yw, N=70):
    """Square of half-side a (D_h = 2a), quarter domain, tensor grid: S, Grad, C+, C-, M."""
    from scipy.sparse import diags, kron, identity
    from scipy.sparse.linalg import splu
    c = 3.0
    s = np.linspace(0, 1, N + 1)
    x = 1 - (np.expm1(c * s) / np.expm1(c))[::-1]; x[0], x[-1] = 0, 1
    dx = np.diff(x); e = np.concatenate(([0.], 0.5 * (x[1:] + x[:-1]), [1.])); v = np.diff(e)
    k = np.zeros(N + 1); k[:-1] += 1 / dx; k[1:] += 1 / dx
    A1 = diags([k, -1 / dx, -1 / dx], [0, 1, -1]); V = diags(v)
    A = (kron(A1, V) + kron(V, A1)).tocsr(); vol = np.kron(v, v)
    X, Y = np.meshgrid(x, x, indexing='ij'); inn = ((X < 1) & (Y < 1)).ravel()
    Ai = A[inn][:, inn].tocsc(); vi = vol[inn]
    w = splu(Ai).solve(vi); M = w @ vi
    y = np.full(vol.size, yw)
    for _ in range(100):
        F = (A @ y)[inn] + vi * K**2 * np.sinh(y[inn])
        d = splu((Ai + diags(vi * K**2 * np.cosh(y[inn]))).tocsc()).solve(-F)
        y[inn] += d
        if np.max(np.abs(d)) < 1e-10: break
    return (vol @ (yw - y), y @ (A @ y), vol @ np.exp(y), vol @ np.exp(-y)), M


def conc(lam_nm):                                       # mol/L for a 1:1 electrolyte
    return EPSR0 * EPS0 * KB * T0 / (2 * QE**2 * (lam_nm * 1e-9)**2) / NA / 1000


def dh(K, yw, geom, ions):
    """Closed-form Debye-Hueckel limit (cosh y -> 1, exp(+-y) -> 1)."""
    from scipy.special import ive
    if geom == 'slit':
        S = yw * (1 - np.tanh(K) / K)
        Gr = yw**2 * K**2 * (np.tanh(K) / (2 * K) - 0.5 / np.cosh(K)**2)
        A = 1.0
    else:
        r = ive(1, K) / ive(0, K)
        S = yw * (0.5 - r / K)
        # int_0^1 I1(Kr)^2 r dr = (I1^2 - I0 I2)/2
        Gr = yw**2 * K**2 * 0.5 * (r**2 - ive(2, K) / ive(0, K))
        A = 0.5
    return ratio((S, Gr, A, A), K, 1e-7, geom, ions, 0.0)


t0 = time.time()
VT0 = KB * T0 / QE * 1e3
p('ELECTROVISCOUS ESTIMATE (assumed zeta, lambda_D, ions, surface conductance)')
p(f'T = {T0} K, eta = {ETA0*1e3:.3f} mPa s, eps_r = {EPSR0}, kT/e = {VT0:.3f} mV')
p('D (1e-9 m2/s):', {k: round(v * 1e9, 3) for k, v in D.items()})
p('ionic strength (mol/L) for lambda_D =', {l: f'{conc(l):.2e}' for l in (0.96, 3, 100, 200, 300)})
c200 = conc(200)
kap = c200 * 1e3 * NA * QE**2 / (KB * T0) * (D['H'] + D['HCO3'])
p(f'consistency: H+/HCO3- at lambda_D = 200 nm gives conductivity {kap*1e4:.2f} uS/cm, pH {-np.log10(c200):.2f} (Ref. [2] states 0.7 uS/cm, pH 5.8, 0.2 um)')

p('\n(A) Debye-Hueckel limit: relative difference of (ratio-1), numerical against closed form')
for z in (0.1, 1.0):
    for ions in ('H+/HCO3-', 'K+/Cl-'):
        d = max(abs((ratio(pb(K, z / VT0, g), K, 1e-7, g, ions, 0.) - 1) / (dh(K, z / VT0, g, ions) - 1) - 1)
                for g in ('slit', 'tube') for K in (0.3, 1, 2, 4, 10, 40, 150))
        p(f'  zeta = {z} mV {ions}: max |difference| = {100*d:.3f} %')
        if z == 0.1: assert d < 0.01
p('  (the 1 mV difference for H+/HCO3- is the first-order term of exp(y) with unequal mobilities, (D+ - D-)/(D+ + D-) e zeta/kT = '
  f'{100*(D["H"]-D["HCO3"])/(D["H"]+D["HCO3"])/VT0:.1f} %)')
for z in (5, 10, 25):
    d = max(abs((ratio(pb(K, z / VT0, g), K, 1e-7, g, 'K+/Cl-', 0.) - 1) / (dh(K, z / VT0, g, 'K+/Cl-') - 1) - 1)
            for g in ('slit', 'tube') for K in (1, 2, 4, 10))
    p(f'  zeta = {z} mV (K+/Cl-): {100*d:.2f} %  (nonlinear effect)')

p('\n(B) Grid refinement (N = 150, 300, 600, 1200) and independent solve_bvp check')
for geom, K, z in (('slit', 2, 100), ('tube', 0.25, 150), ('tube', 2, 200), ('tube', 60, 200), ('slit', 40, 100)):
    v = [ratio(pb(K, z / VT0, geom, n), K, 1e-7, geom, 'K+/Cl-', 0.) - 1 for n in (150, 300, 600, 1200)]
    m = 0 if geom == 'slit' else 1
    yw = z / VT0
    f = lambda x, Y: np.vstack((Y[1], K**2 * np.sinh(np.clip(Y[0], -50, 50)) - (m * Y[1] / np.maximum(x, 1e-12)),
                                (yw - Y[0]) * x**m, Y[1]**2 * x**m, np.exp(np.clip(Y[0], -50, 50)) * x**m, np.exp(-Y[0]) * x**m))
    bc = lambda A, B: np.array([A[1], B[0] - yw, A[2], A[3], A[4], A[5]])
    x = np.unique(np.concatenate((np.linspace(1e-6, 1, 200), 1 - np.geomspace(1e-6, 0.5, 200))))
    g0 = np.zeros((6, x.size)); g0[0] = yw * np.exp(-K * (1 - x)); g0[1] = K * g0[0]
    sb = solve_bvp(f, bc, x, g0, tol=1e-8, max_nodes=40000)
    q = ratio(sb.y[2:, -1], K, 1e-7, geom, 'K+/Cl-', 0.) - 1
    p(f'  {geom} K={K} zeta={z}: ' + ' '.join(f'{t:.6f}' for t in v) +
      f' | order {np.log2(abs((v[1]-v[2])/(v[2]-v[3]))):.2f} | N=300 error {100*abs(v[1]/v[3]-1):.3f} % | solve_bvp {q:.6f} (status {sb.status})')
    assert abs(v[1] / v[3] - 1) < 0.01 and abs(q / v[3] - 1) < 0.01

p('\n(C) Largest ratio over K = a/lambda_D and |zeta| = 25-200 mV without surface conductance (size-independent)')
Kg = np.geomspace(0.05, 100, 60); zg = np.arange(25, 201, 12.5)
for geom in ('slit', 'tube'):
    sols = {(K, z): pb(K, z / VT0, geom) for K in Kg for z in zg}
    for ions in IONS:
        R = {k: ratio(v, k[0], 1e-7, geom, ions, 0.) for k, v in sols.items()}
        k = max(R, key=R.get)
        p(f'  {geom:4s} {ions:9s}: max {R[k]:.3f} at a/lambda_D = {k[0]:.2f} (size/lambda_D = {2*k[0]:.2f}), |zeta| = {k[1]:.0f} mV')
        p('        max over K at |zeta| = ' + ', '.join(f'{z:.0f}: {max(R[(K, z)] for K in Kg):.3f}' for z in (25, 50, 75, 100, 150, 200)))

p('\n(C2) Square solved directly against the tube of equal D_h (K_s = 0; a = D_h/2)')
sq = {}
Kq = np.geomspace(0.2, 2.0, 9)
for n in (35, 70):
    sq[n] = {(K, z): square(K, z / VT0, n) for K in Kq for z in ((100, 150, 200) if n == 70 else (200,))}
p(f'  shape constant M (quarter section) = {sq[70][(Kq[0], 200)][1]:.5f} (series value 0.14058)')
for ions in IONS:
    R = {k: ratio(v[0], k[0], 1e-7, 'sq', ions, 0., M=v[1]) for k, v in sq[70].items()}
    t = {k: ratio(pb(k[0], k[1] / VT0, 'tube'), k[0], 1e-7, 'tube', ions, 0.) for k in R}
    k = max(R, key=R.get)
    k5 = (k[0], 200); c = ratio(sq[35][k5][0], k5[0], 1e-7, 'sq', ions, 0., M=sq[35][k5][1])
    p(f'  {ions:9s}: square max {R[k]:.3f} at D_h/lambda_D = {2*k[0]:.2f}, {k[1]} mV; tube max on the same points {max(t.values()):.3f}; '
      f'largest |square - tube| {max(abs(R[i]-t[i]) for i in R):.4f}; grid 35/70 at 200 mV {c:.4f}/{R[k5]:.4f}; '
      f'square max x bound = {R[k]*BOUND:.3f}')

p('\n(D) Data sets: estimated ratio over |zeta| = 25-200 mV and the stated lambda_D range')
p('    size = tube radius R, slit height H or square D_h; square -> tube of equal D_h.')
p('    "exceeds": lowest measured value of the group > 1.243 x largest estimate of the group (rough product, not a theorem)')
rows = list(csv.DictReader(open(os.path.join(HERE, 'data', 'water_viscosity_data_public.csv'), encoding='utf-8-sig')))


def sel(src, geo, lo, hi, el=None):
    r = []
    for w in rows:
        s = float(w['size_value_nm'])
        if w['source'] == src and w['geometry'].startswith(geo) and lo <= s <= hi and w['in_89_water_rows'] == 'yes':
            salt = 'KCl' in w['electrolyte'] or 'NaCl' in w['electrolyte']
            if salt != bool(el): continue
            r.append((s, float(w['eta_ratio']), float(w['eta_ratio_unc']), w['id'], w['temperature_C']))
    return r


W = LAMD; P = LAMD[LAMD >= 100]
G = [('Churaev [1] tube R 41-60, ~20 C', 'tube', 1.0, [r for r in sel('Churaev_1970', 'cyl', 41, 60) if r[3] in ('R001', 'R002', 'R003')], None),
     ('Churaev [1] tube R 48, 19-54 C', 'tube', 1.0, [r for r in sel('Churaev_1970', 'cyl', 48, 48) if float(r[4]) < 55], None),
     ('Churaev [1] tube R 181-255', 'tube', 1.0, sel('Churaev_1970', 'cyl', 180, 256), None),
     ('Haneveld [3] slit H 10.5', 'slit', 0.5, sel('Haneveld_2008', 'slit', 10, 11), None),
     ('Tas [2] slit H 53', 'slit', 0.5, [r for r in sel('Tas_2004', 'slit', 52, 55) if r[3] != 'R070'], None),
     ('Tas [2] slit H 53, 0.1 M NaCl', 'slit', 0.5, sel('Tas_2004', 'slit', 52, 55, 1), ('Na+/Cl-', [0.96])),
     ('Kazoe [4] plate H 234', 'slit', 0.5, sel('Kazoe_2022', 'plate', 234, 234), None)]
for s, src, n in ((73, 'Kazoe_2023', '[5]'), (119, 'Kazoe_2023', '[5]'), (190, 'Kazoe_2022', '[4]'), (200, 'Li_2012', '[6]'),
                  (393, 'Li_2012', '[6]'), (394, 'Kazoe_2022', '[4]'), (491, 'Li_2012', '[6]')):
    G.append((f'{src.split("_")[0]} {n} square D_h {s}', 'tube', 0.5, sel(src, 'square', s, s), None))
G.append(('Kazoe [4] square D_h 190, 10 mM KCl', 'tube', 0.5, sel('Kazoe_2022', 'square', 190, 190, 1), ('K+/Cl-', [3.0])))
cache = {}


def est(geom, a_nm, lams, ions, Ks, zs=ZETA):
    v = []
    for l in lams:
        for z in zs:
            k = (geom, a_nm, l, z)
            if k not in cache: cache[k] = pb(a_nm / l, z / VT0, geom)
            v.append(ratio(cache[k], a_nm / l, a_nm * 1e-9, geom, ions, Ks))
    return min(v), max(v)


for name, geom, fac, rr, salt in G:
    assert rr, name
    lo, hi = min(r[1] for r in rr), max(r[1] for r in rr)
    sizes = sorted({r[0] * fac for r in rr})
    unc = [r[2] for r in rr if r[1] == lo][0]
    p(f'\n  {name}: measured {lo:.3f}' + (f'-{hi:.3f}' if hi > lo else '') + f' (unc. {unc:.3f}), n = {len(rr)}; '
      f'ratio needed to bring the measured values to the bound {lo/BOUND:.3f}-{hi/BOUND:.3f}')
    cases = [(salt[0], salt[1], 'stated')] if salt else [('H+/HCO3-', P, '100-300'), ('H+/HCO3-', W, '3-300'), ('K+/Cl-', P, '100-300'), ('K+/Cl-', W, '3-300'), ('Na+/Cl-', W, '3-300')]
    for ions, lams, lab in cases:
        t = []
        for Ks in KS:
            e = [est(geom, a, lams, ions, Ks) for a in sizes]
            mn, mx = min(x[0] for x in e), max(x[1] for x in e)
            t.append(f'Ks={Ks:.0e}: {mn:.3f}-{mx:.3f} -> {BOUND*mx:.3f} {"exceeds" if lo > BOUND*mx else "NOT all"} (margin/unc {(lo-BOUND*mx)/unc:+.1f})')
        p(f'     {ions:9s} lambda_D {lab:8s}: ' + ' | '.join(t))

p('\n(E) Tube R = 41-60 nm: |zeta| dependence of the largest ratio (K_s = 0)')
for ions in ('H+/HCO3-', 'K+/Cl-'):
    for lams, lab in ((P, '100-300'), (W, '3-300')):
        p(f'  {ions:9s} lambda_D {lab}: ' + ', '.join(f'{z:.0f} mV {max(est("tube", a, lams, ions, 0., [z])[1] for a in (41.25, 53.03, 59.76)):.3f}' for z in ZETA))
p('  point by point, lambda_D 3-300 nm, |zeta| 25-200 mV, K_s = 0:')
for R, meas in ((41.25, 1.339), (59.76, 1.361), (53.03, 1.407)):
    e1, e2 = est('tube', R, W, 'H+/HCO3-', 0.)[1], est('tube', R, W, 'K+/Cl-', 0.)[1]
    p(f'    R {R}: measured {meas}; H+/HCO3- {e1:.3f} (x bound {e1*BOUND:.3f}); K+/Cl- {e2:.3f} (x bound {e2*BOUND:.3f})')

p('\n(F) Salt against pure water in the same channels (from the sources)')
rp, rk = 6.92, 6.62; q = rp / rk
p(f'  Kazoe [4], square 190 nm, fluid resistance pure/10 mM KCl = {q:.3f} +- {q*np.hypot(0.21/rp, 0.10/rk):.3f} (Table 1 of [4])')
dw = np.mean([r[1] for r in G[4][3]]); sw = np.mean([r[1] for r in G[5][3]])
p(f'  Tas [2], slit 53 nm, mean demineralized {dw:.3f} / mean 0.1 M NaCl {sw:.3f} = {dw/sw:.3f} (read from Fig. 4 of [2]; stated error 0.11)')

p('\n(G) Temperature at fixed zeta and ionic strength, tube R = 48 nm, D ~ T/eta (assumption), K+/Cl- and H+/HCO3-')
for t, eta in ((25.0, 0.890e-3), (68.9, 0.410e-3)):
    T = t + 273.15; er = 87.740 - 0.40008 * t + 9.398e-4 * t**2 - 1.410e-6 * t**3
    for ions in ('H+/HCO3-', 'K+/Cl-'):
        v = []
        for z in ZETA:
            for l in LAMD:
                K = 48 / (l * np.sqrt(er * T / (EPSR0 * T0)))
                v.append(ratio(pb(K, z * 1e-3 * QE / (KB * T), 'tube'), K, 48e-9, 'tube', ions, 0., T, eta, er, (T / T0) * (ETA0 / eta)))
        p(f'  {t} C {ions:9s}: largest ratio {max(v):.3f}')
p(f'\nruntime {time.time()-t0:.1f} s')
with open(os.path.join(HERE, 'electroviscous_estimate_output.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(out) + '\n')
