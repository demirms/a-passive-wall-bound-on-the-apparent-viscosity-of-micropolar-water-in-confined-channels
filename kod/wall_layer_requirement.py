"""How thick and how viscous must a wall layer be to reach the tube and square-channel data?

Newtonian two-layer fluid: viscosity m eta_c in a layer of uniform thickness d along the wall, eta_c in the core.
Core viscosity: (i) eta_c = eta0 (two-layer Newtonian estimate, no spin);
 (ii) eta_c = (1 + rho) eta0, rho = eta_r/eta0 at 299 K or 284 K. By the variable-coefficient bound
      mu_app <= mu_N[mu + kappa], (ii) with m -> infinity gives the smallest layer thickness that any passive no-slip wall
      permits if the coefficients keep their molecular-dynamics values outside the layer (necessary condition).
What the sources measure:
  Kazoe [4, 5]: steady mass flow rate through channels of known size -> flow resistance, x = Q_N/Q.
  Li [6]: slope of (dx)^2/dt against external pressure in first filling of dry channels. Liquid that fills the whole section
      gives mean velocity Q/area, hence x = Q_N/Q as well (closure F). The D_h^2 of their Eq. (2) governs the propagation of
      the size error, not this closure.
  Churaev [1]: slope of the meniscus velocity against pressure; the meniscus moves over a wetting film left by its recession.
      If the layer stays in place ahead of the meniscus, velocity = Q/(core area) and x = (core area fraction) Q_N/Q
      (closure C; m -> infinity gives their Eq. (6), x = [r/(r-h0)]^2). If the layer must be filled, closure F holds.
Both closures are printed for the filling data; the primary one is marked *.
Output: wall_layer_requirement_output.txt.  Data: data/water_viscosity_data_public.csv.
"""
import csv
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.optimize import brentq

OUT = []


def log(t=''):
    print(t, flush=True); OUT.append(t)


def tube_ratio(s, m):
    """Q_N/Q for layer thickness s = d/R (viscosity of the core = 1)."""
    c = (1 - s)**4
    return 1 / (c + (1 - c) / m)


def square_ratio(s, m, n=1, _c={}):
    """Q_N/Q for layer thickness d = s a in a square of side a; quarter section, Q1 elements aligned with the layer."""
    key = (round(s, 14), n)
    if key not in _c:
        nl, nc = 20 * n, 28 * n
        x = np.r_[np.linspace(0, s, nl + 1), np.linspace(s, .5, nc + 1)[1:]]
        h = np.diff(x); N = len(h)
        one = lambda v: (sp.diags([np.r_[v, 0] + np.r_[0, v], -v, -v], [0, 1, -1]))
        mass = lambda v: (sp.diags([(np.r_[v, 0] + np.r_[0, v]) / 3, v / 6, v / 6], [0, 1, -1]))
        lay = np.r_[np.ones(nl), np.zeros(nc)]
        K, M, Kc, Mc = one(1 / h), mass(h), one((1 - lay) / h), mass((1 - lay) * h)
        full = sp.kron(K, M) + sp.kron(M, K)
        core = sp.kron(Kc, Mc) + sp.kron(Mc, Kc)
        I = np.arange((N + 1)**2).reshape(N + 1, N + 1)[1:, 1:].ravel()      # wall at x = 0 and y = 0
        w = np.r_[h, 0] / 2 + np.r_[0, h] / 2
        F = np.outer(w, w).ravel()[I]
        full, core = full.tocsr()[I][:, I], core.tocsr()[I][:, I]
        _c[key] = full, core, F, F @ splu(full.tocsc()).solve(F)
    full, core, F, qN = _c[key]
    return qN / (F @ splu((m * (full - core) + core).tocsc()).solve(F))


def ratio(kind, closure, s, m):
    r = tube_ratio(s, m) if kind == 'tube' else square_ratio(s, m)
    area = (1 - s)**2 if kind == 'tube' else (1 - 2 * s)**2
    return r * (area if closure == 'C' else 1)


def dmin(kind, closure, size, x, eta_c=1.):
    """Thickness for an immobile layer (m -> infinity); size = R or side a."""
    c = min(1., (eta_c / x))**(1 / (4 if closure == 'F' else 2))
    return size * (1 - c) * (1 if kind == 'tube' else .5)


def need_m(kind, closure, size, d, x):
    s = d / size
    lim = (1 - s if kind == 'tube' else 1 - 2 * s)**(-4 if closure == 'F' else -2)
    if lim <= x:
        return np.inf
    return 10**brentq(lambda q: ratio(kind, closure, s, 10**q) - x, 0, 9, xtol=1e-6)


def need_d(kind, closure, size, m, x):
    top = 1 - 1e-6 if kind == 'tube' else .5 - 1e-4
    f = lambda s: ratio(kind, closure, s, m) - x
    s = np.linspace(1e-4, top, 25)                      # smallest root; none if the layer cannot reach x
    v = [f(t) for t in s]
    for i in range(24):
        if v[i] < 0 <= v[i + 1]:
            return size * brentq(f, s[i], s[i + 1], xtol=1e-7)
    return np.nan


if __name__ == '__main__':
    log('Checks')
    log('  m = 1: tube %.12f, square %.12f (must be 1)' % (tube_ratio(.2, 1.), square_ratio(.1, 1.)))
    a, b = square_ratio(.1, 5.), square_ratio(.1, 5., 2)
    log('  square, d/a = 0.1, m = 5: %.6f; refined mesh %.6f; relative change %.1e' % (a, b, abs(a / b - 1)))
    log('  square, d/a = 0.1, m = 1e8: %.6f; core-only law (1 - 2d/a)^-4 = %.6f' % (square_ratio(.1, 1e8), .8**-4))
    log('  Churaev layer: R = 50 nm, h0 = 8 nm: closure C returns h0 = %.4f nm from x = %.4f (their Eq. (6)); with closure F the same layer would give x = %.4f'
        % (dmin('tube', 'C', 50, (50 / 42)**2), (50 / 42)**2, (50 / 42)**4))
    rows = {r['id']: r for r in csv.DictReader(open('data/water_viscosity_data_public.csv', encoding='utf-8-sig'))}
    pts = [('R003', 'tube', 'CF'), ('R001', 'tube', 'CF'), ('R002', 'tube', 'CF'), ('R080', 'square', 'F'), ('R081', 'square', 'F'),
           ('R072', 'square', 'F'), ('R034', 'square', 'FC'), ('R035', 'square', 'FC'), ('R073', 'square', 'F'), ('R036', 'square', 'FC')]
    e299, e284 = 1 + .17 / .70, 1 + .17 / .92
    log('\nTable A. Smallest layer thickness d (nm), immobile layer (m -> infinity). size: R (tube) or side a = D_h (square).')
    log('eta_c = eta0: Newtonian two-layer estimate; eta_c = %.3f, %.3f eta0: necessary condition from the bound (299 K, 284 K).' % (e299, e284))
    log('low = same with the measured value reduced by its uncertainty.')
    log('id   | source       | section | size | x     | unc   | closure | d(eta0) | d(eta0),low | d(299K) | d(299K),low | d(284K)')
    A = {}
    for i, kind, cl in pts:
        r = rows[i]
        size, x, u = float(r['size_value_nm']), float(r['eta_ratio']), float(r['eta_ratio_unc'])
        for j, c in enumerate(cl):
            v = [dmin(kind, c, size, x), dmin(kind, c, size, x - u), dmin(kind, c, size, x, e299), dmin(kind, c, size, x - u, e299), dmin(kind, c, size, x, e284)]
            A[i, c] = v
            log('%s | %-12s | %-7s | %6.2f | %.3f | %.3f | %s%s | ' % (i, r['source'], kind, size, x, u, c, '*' if j == 0 else ' ') + ' | '.join('%6.2f' % q for q in v))
    log('\nTable B. Layer viscosity multiplier m needed at a given thickness d (core eta0; "-" = not reachable at any m).')
    ds = (2, 5, 8, 10, 15, 20, 24, 30, 50, 80)
    log('id   | size | x | closure | ' + ' | '.join('d=%d' % d for d in ds))
    for i, kind, cl in pts:
        size, x = float(rows[i]['size_value_nm']), float(rows[i]['eta_ratio'])
        for c in cl:
            v = [need_m(kind, c, size, d, x) if d < size * (1 if kind == 'tube' else .5) else None for d in ds]
            log('%s | %6.2f | %.3f | %s | ' % (i, size, x, c) + ' | '.join('' if q is None else '-' if np.isinf(q) else '%.3g' % q for q in v))
    log('\nTable C. Layer thickness d (nm) needed at a given multiplier m (core eta0; "-" = not reachable).')
    ms = (2, 3, 4.55, 10, 30, 100)
    log('id   | size | x | closure | ' + ' | '.join('m=%g' % m for m in ms) + ' | m=inf')
    for i, kind, cl in pts:
        size, x = float(rows[i]['size_value_nm']), float(rows[i]['eta_ratio'])
        for c in cl:
            v = [need_d(kind, c, size, m, x) for m in ms]
            log('%s | %6.2f | %.3f | %s | ' % (i, size, x, c) + ' | '.join('-' if np.isnan(q) else '%.1f' % q for q in v) + ' | %.1f' % A[i, c][0])
    log('\nLayer of Li et al. [6] (24 nm, 3.95 mPa s, bulk 0.868 mPa s, m = %.2f; fitted there with an area-averaged viscosity, Eq. (4)).' % (3.95 / .868))
    m = 3.95 / .868
    for i in ('R034', 'R035', 'R036', 'R037', 'R080', 'R081', 'R072', 'R073'):
        a, x = float(rows[i]['size_value_nm']), float(rows[i]['eta_ratio'])
        av = 1 + (m - 1) * (1 - (1 - 48 / a)**2)
        log('  %s D_h = %6.1f nm: measured %.3f; area average %.3f; two-layer flow-rate ratio %.3f' % (i, a, x, av, square_ratio(24 / a, m)))
    sq = [A[i, 'F'] for i, k, c in pts if k == 'square']
    tC, tF = [A[i, 'C'] for i, k, c in pts if k == 'tube'], [A[i, 'F'] for i, k, c in pts if k == 'tube']
    rg = lambda L, j: '%.1f-%.1f' % (min(q[j] for q in L), max(q[j] for q in L))
    log('\nRanges (nm)')
    log('  tubes 41-60 nm, closure C: immobile layer %s; necessary with core at 299 K %s, 284 K %s' % (rg(tC, 0), rg(tC, 2), rg(tC, 4)))
    log('  tubes 41-60 nm, closure F: immobile layer %s; necessary with core at 299 K %s, 284 K %s' % (rg(tF, 0), rg(tF, 2), rg(tF, 4)))
    log('  squares 73-491 nm, closure F: immobile layer %s; necessary with core at 299 K %s (low values %s), 284 K %s'
        % (rg(sq, 0), rg(sq, 2), rg(sq, 3), rg(sq, 4)))
    log('  fraction of the half-width a/2 (299 K, necessary): %.0f-%.0f %%' % (
        min(200 * A[i, 'F'][2] / float(rows[i]['size_value_nm']) for i, k, c in pts if k == 'square'),
        max(200 * A[i, 'F'][2] / float(rows[i]['size_value_nm']) for i, k, c in pts if k == 'square')))
    xs = [float(rows[i]['eta_ratio']) for i, k, c in pts if k == 'square']
    log('  local viscosity: mu + kappa must reach at least the measured ratio somewhere, squares %.2f-%.2f eta0' % (min(xs), max(xs)))
    log('  if eta_r/eta0(x) nowhere exceeds 0.243, local eta0 must reach at least %.2f-%.2f times the bulk value somewhere' % (min(xs) / e299, max(xs) / e299))
    pred = {'R080': 1.040, 'R081': 1.025, 'R072': 1.016, 'R034': 1.015, 'R035': 1.008, 'R073': 1.008, 'R036': 1.006}   # Table 3 (rounded)
    sup = [float(rows[i]['eta_ratio']) / p - 1 for i, p in pred.items()]
    log('  wall power needed with constant coefficients, Pi/(G Q) >= mu_app/mu_app(BC1) - 1: squares %.2f-%.2f (predictions of Table 3)' % (min(sup), max(sup)))
    open('wall_layer_requirement_output.txt', 'w', encoding='utf-8').write('\n'.join(OUT) + '\n')
