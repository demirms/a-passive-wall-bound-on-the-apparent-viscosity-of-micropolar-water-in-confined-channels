"""Passive-wall comparison and outer bounds for position-dependent coefficients.

Statement checked: bounded coefficients of (x, y) with kappa >= c, 2 mu + kappa >= c, gamma - |beta| >= c and
3 alpha + beta + gamma >= c for some c > 0.  With mu_N[eta] the apparent viscosity of a Newtonian fluid of local viscosity
eta(x, y) in the same section,
  mu_N[mu + kappa/2] <= mu_app(BC4) <= mu_app <= mu_app(BC1) <= mu_N[mu + kappa]   for every wall with Pi <= 0.
 (A) SymPy: the pointwise identities of check_passive_wall_comparison.py with coefficients that are functions of (x, y).
 (B) slit, constant coefficients: BC1 value against the closed form (17) (recovers the constant-coefficient result).
 (C) slit: layered and smooth profiles, BC1, BC3-type, BC4 and mixed walls.
 (D) square: wall-distance profiles and random cell values, BC1, BC4, random nonlocal passive walls with a skew part.
 (E) why the weaker BC1 conditions (gamma > 0, alpha + beta + gamma > 0) do not suffice when beta varies:
     lowest eigenvalue of the spin-gradient energy on zero-trace fields, constant beta against variable beta.
As in the companion script, the discrete ordering is algebraic; it checks implementation and signs.
Output: check_variable_coefficient_bound_output.txt.  Seed 17230.
"""
import sys
import numpy as np
import scipy.sparse as sp
from scipy.linalg import solveh_banded, eigh
from scipy.sparse.linalg import splu
import check_passive_wall_comparison as P
from paper_common import slit_muapp, lam

log = P.log


def slit(mu, k, g, h, A1=0., A2=0., bc1=False):
    """Linear elements on (0, sum h); w = 0 at both walls; spin v; energy (mu+k) w'^2 + 2 k v w' + 2 k v^2 + g v'^2.
    Wall couple = -A v.  Returns Q and Pi for G = 1.  Unknown order (w0, v0, w1, v1, ...), banded solver."""
    N = len(h)
    n = 2 * (N + 1)
    ab = np.zeros((4, n))
    f = np.zeros(n)
    a = (mu + k) / h
    b = k / 2
    c = k * h / 2 + g / h
    d = k * h / 2 - g / h
    i = 2 * np.arange(N)

    def add(r, s, v):                                   # upper storage, r <= s
        np.add.at(ab, (3 + r - s, s), v)
    add(i, i, a); add(i + 2, i + 2, a); add(i, i + 2, -a)
    add(i + 1, i + 1, c); add(i + 3, i + 3, c); add(i + 1, i + 3, d)
    add(i, i + 1, -b); add(i + 2, i + 3, b); add(i + 1, i + 2, b); add(i, i + 3, -b)
    f[i] += h / 2; f[i + 2] += h / 2
    ab[3, 1] += A1; ab[3, n - 1] += A2
    big = [0, n - 2] + ([1, n - 1] if bc1 else [])
    for j in big:
        ab[3, j] += 1e14 * ab[3].max(); f[j] = 0
    u = solveh_banded(ab, f)
    return f @ u, -(A1 * u[1]**2 + A2 * u[-1]**2) if not bc1 else 0.


def newton_slit(eta, h):
    """Exact flow rate for piecewise constant eta(x) with no slip at both ends, G = 1."""
    x = np.r_[0, np.cumsum(h)]
    m0, m1 = np.diff(x), np.diff(x**2) / 2
    m2 = np.diff(x**3) / 3
    c = np.sum(m1 / eta) / np.sum(m0 / eta)
    return np.sum((m2 - 2 * c * m1 + c**2 * m0) / eta)


if __name__ == '__main__':
    rng = np.random.default_rng(17230)
    bad = 0
    log('(A) symbolic residuals, coefficients functions of (x, y)')
    for a, b in P.symbolic(True).items():
        log('  %-62s %s' % (a, b)); bad += b != 0
    log('(B) slit, constant coefficients, BC1: finite elements (extrapolated, 2000/4000 elements) against Eq. (17)')
    for mu, k, g, H in ((1., 1., 1., 2.), (1., 1., 1., 20.), (.53, .34, 2.1, 53.), (-.2, 1., .5, 5.)):
        v = [H**3 / 12 / slit(np.full(N, mu), np.full(N, k), np.full(N, g), np.full(N, H / N), bc1=True)[0] for N in (2000, 4000)]
        num, ex = v[1] + (v[1] - v[0]) / 3, slit_muapp(mu, k, g, H / 2)
        log('  (mu, kappa, gamma, H) = %s: %.9f  %.9f  relative difference %.1e' % ((mu, k, g, H), num, ex, abs(num / ex - 1)))
        bad += abs(num / ex - 1) > 1e-6
    log('(C) slit with variable mu, kappa, gamma')
    N = 1500
    h = np.full(N, 1 / N)
    x = (np.arange(N) + .5) / N
    cnt = viol = 0
    for c in range(200):
        L = rng.uniform(.01, .3)
        dist = np.minimum(x, 1 - x)
        p = (dist < L).astype(float) if c % 2 else np.exp(-dist / L)
        k = 1 + rng.uniform(-.8, 8) * p
        mu = -.45 * k + rng.uniform(.05, 2) + rng.uniform(0, 20) * p
        g = 10**rng.uniform(-4, 0) * (1 + rng.uniform(-.8, 10) * p)
        lo, hi = newton_slit(mu + k, h), newton_slit(mu + k / 2, h)
        q1, q4 = slit(mu, k, g, h, bc1=True)[0], slit(mu, k, g, h)[0]
        for A1, A2 in (10**rng.uniform(-3, 2, 2), (0., 10**rng.uniform(-3, 2))):
            q, Pi = slit(mu, k, g, h, A1, A2)
            cnt += 1
            viol += not (Pi <= 0 and lo * (1 - 1e-5) <= q1 <= q * (1 + 1e-9) and q <= q4 * (1 + 1e-9) and q4 <= hi * (1 + 1e-5))
    log('  %d cases (100 layered, 100 smooth profiles; two passive walls each), violations %d (tolerance on the outer bounds 1e-5)' % (cnt, viol))
    bad += viol
    log('(D) square with variable alpha, beta, gamma, mu, kappa')
    N = 24
    gr = np.linspace(0, 1, N + 1)
    keep = np.ones((N, N), bool)
    xc = (np.arange(N) + .5) / N
    dist = np.minimum(np.minimum(xc[:, None], 1 - xc[:, None]), np.minimum(xc[None, :], 1 - xc[None, :]))
    cnt = viol = 0
    worst = 0.
    for c in range(60):
        prof = (lambda: np.exp(-dist / rng.uniform(.02, .3)) * rng.uniform(0, 8)) if c % 2 else (lambda: rng.uniform(0, 4, (N, N)))
        k = .2 + prof()
        mu = -.45 * k + .05 + prof()
        ga = 10**rng.uniform(-3, 0) * (.2 + prof())
        be = rng.uniform(-.95, .95, (N, N)) * ga
        al = (-(be + ga) + rng.uniform(.05, 4, (N, N)) * ga) / 3
        A, F, wall, wt, num = P.assemble(gr, gr, keep, mu, k, al, be, ga)
        m = num.size
        sid = np.r_[wall + m, wall + 2 * m]
        fr = np.setdiff1d(np.arange(m), wall)

        def qn(eta):
            An = P.assemble(gr, gr, keep, eta, 0., 0., 0., 0.)[0][:m, :m]
            return F[fr] @ splu(An[fr][:, fr].tocsc()).solve(F[fr])
        f1, f4 = P.solve(A, F, np.r_[wall, sid]), P.solve(A, F, wall)
        f = P.solve(A, F, wall, P.random_wall(rng, wall, wt, m, True))
        Q, Pi, r = P.balance(A, F, wall, m, f, f1, f4)
        worst = max(worst, r); cnt += 1
        e = 1 + 1e-10
        viol += not (Pi <= 0 and qn(mu + k) <= F @ f1 * e and F @ f1 <= Q * e and Q <= F @ f4 * e and F @ f4 <= qn(mu + k / 2) * e)
    log('  %d cases (30 wall-distance, 30 random cell profiles), violations %d, largest identity residual %.1e' % (cnt, viol, worst))
    bad += viol
    log('(E) zero-trace fields, gamma = 1, alpha = -beta (so alpha + beta + gamma = 1 > 0): lowest eigenvalue of int Phi_g / int |grad nu|^2')
    N = 16
    gr = np.linspace(0, 1, N + 1)
    keep = np.ones((N, N), bool)
    xc = (np.arange(N) + .5) / N
    sgn = np.sign(np.sin(2 * np.pi * xc))[:, None] * np.sign(np.sin(2 * np.pi * xc))[None, :]
    ev = []
    for name, be in (('beta = 5 constant', np.full((N, N), 5.)), ('beta = 5 sign(sin 2 pi x sin 2 pi y)', 5. * sgn)):
        def mat(b, al):
            A, F, wall, wt, num = P.assemble(gr, gr, keep, 0., 0., al, b, 1.)
            m = num.size
            fr = np.setdiff1d(np.arange(m), wall)
            i = np.r_[fr + m, fr + 2 * m]
            return A[i][:, i].toarray()
        ev.append(eigh(mat(be, -be), mat(0., 0.), eigvals_only=True, subset_by_index=[0, 0])[0])
        log('  %-38s %.6f' % (name, ev[-1]))
    bad += not (abs(ev[0] - 1) < 1e-9 and ev[1] < 0)
    log('  constant beta: the beta term integrates to zero together with alpha; variable beta: it does not, and the energy can be negative')
    log('RESULT:', 'PASS' if bad == 0 else 'FAIL')
    open('check_variable_coefficient_bound_output.txt', 'w', encoding='utf-8').write('\n'.join(P.OUT) + '\n')
    sys.exit(0 if bad == 0 else 1)
