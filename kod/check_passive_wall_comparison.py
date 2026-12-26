"""Comparison of the flow rates of no-slip walls with non-positive total wall power (constant coefficients).

Notation: field f = (w, nu_x, nu_y), test field g = (u, phi_x, phi_y),
  E[f, g] = symmetric form with E[f, f] = int Phi dA (Eq. (5)),   Pi = oint m_(n).nu ds (total wall power).
Statement checked:  G (Q - Q1) = E[f - f1] - Pi,   G (Q4 - Q) = E[f - f4] - Pi   (1 = BC1, 4 = BC4),
hence Pi <= 0  =>  Q1 <= Q <= Q4  =>  mu + k/2 <= mu_app(BC4) <= mu_app <= mu_app(BC1) < mu + k.

 (A) SymPy: Eqs. (3)-(5) from the stresses (1), (2); Green identity; polarization; axial spin.
 (B) Tube: closed form, four wall laws (two nonlinear); power from the traction, dissipation by quadrature.
 (C) Q1 finite elements on the square and on an L-shaped section: BC2, random local/nonlocal walls whose
     law has a skew part (no variational principle), cubic wall, and passive Navier slip (upper part only).
     In (C) the ordering is an algebraic property of the discrete system, so (C) checks the implementation, the signs
     and the traction, and gives mesh-converged values; it is not an independent proof.
Output: check_passive_wall_comparison_output.txt.  Seed 17229.
"""
import sys
import numpy as np
import sympy as s
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.special import iv
from scipy.optimize import brentq

OUT = []


def log(*a):
    t = ' '.join(str(x) for x in a)
    print(t, flush=True)
    OUT.append(t)


# ---------------------------------------------------------------- (A) symbolic
def symbolic(variable=False):
    """Return the residuals of the pointwise identities; coefficients are functions of (x, y) if variable."""
    x, y, G = s.symbols('x y G')
    F = lambda n: s.Function(n)(x, y)
    w, n1, n2, u, p1, p2 = [F(n) for n in ('w', 'n1', 'n2', 'u', 'p1', 'p2')]
    mu, k, al, be, ga = [F(n) if variable else s.Symbol(n) for n in ('mu', 'k', 'al', 'be', 'ga')]
    X = (x, y)
    d = lambda f, i: s.diff(f, X[i])
    nu, ph = (n1, n2, 0), (p1, p2, 0)
    dv = lambda f, i: d(f, i) if i < 2 else s.Integer(0)
    # force stress t_kz (k = x, y) and couple stress m_kl from Eqs. (1), (2); v = w e_z
    tz = [mu * dv(w, a) + k * (dv(w, a) - sum(s.LeviCivita(a, 2, m) * nu[m] for m in range(3))) for a in range(2)]
    # skew part: eps_lmn t_mn (sum over m, n) with v_{n,m} = d_m v_n
    v = (0, 0, w)
    full = lambda a, b: mu * (dv(v[a], b) + dv(v[b], a)) + k * (dv(v[b], a) - sum(s.LeviCivita(a, b, m) * nu[m] for m in range(3)))
    div = d(n1, 0) + d(n2, 1)
    mm = lambda a, l: al * div * int(a == l) + be * dv(nu[a], l) + ga * dv(nu[l], a)
    momz = d(tz[0], 0) + d(tz[1], 1) + G
    spin = [d(mm(0, l), 0) + d(mm(1, l), 1) + sum(s.LeviCivita(l, a, b) * full(a, b) for a in range(3) for b in range(3))
            for l in range(2)]
    C = lambda f: (d(f, 1), -d(f, 0))
    dot = lambda a, b: a[0] * b[0] + a[1] * b[1]
    grad = lambda f: (d(f, 0), d(f, 1))

    def form(w_, nu_, u_, ph_):
        dn, dp = nu_[:2], ph_[:2]
        r = (mu + k) * dot(grad(w_), grad(u_)) - k * (dot(dn, C(u_)) + dot(dp, C(w_))) + 2 * k * dot(dn, dp)
        r += al * (d(dn[0], 0) + d(dn[1], 1)) * (d(dp[0], 0) + d(dp[1], 1))
        r += sum(be * d(dn[a], l) * d(dp[l], a) + ga * d(dn[l], a) * d(dp[l], a) for a in range(2) for l in range(2))
        return r
    half = [c / 2 - q for c, q in zip(C(w), nu)]
    Phi = (mu + k / 2) * dot(grad(w), grad(w)) + 2 * k * dot(half, half) + al * div**2 \
        + sum(be * d(nu[a], l) * d(nu[l], a) + ga * d(nu[l], a)**2 for a in range(2) for l in range(2))
    flux = [u * tz[a] + sum(mm(a, l) * ph[l] for l in range(2)) for a in range(2)]
    res = {'Phi(f) - form(f,f)': Phi - form(w, nu, w, nu),
           'form symmetric': form(w, nu, u, ph) - form(u, ph, w, nu),
           'u*(momentum) + phi.(spin) = div(flux) + G u - form(f,g)':
               u * momz + ph[0] * spin[0] + ph[1] * spin[1] - (d(flux[0], 0) + d(flux[1], 1) + G * u - form(w, nu, u, ph))}
    if not variable:
        lap = lambda f: d(d(f, 0), 0) + d(d(f, 1), 1)
        res['Eq. (3)'] = momz - ((mu + k) * lap(w) + k * (d(n2, 0) - d(n1, 1)) + G)
        for l in range(2):
            res['Eq. (4), component %d' % (l + 1)] = spin[l] - (ga * lap(nu[l]) + (al + be) * d(div, l) + k * C(w)[l] - 2 * k * nu[l])
    return {a: s.simplify(s.expand(b.doit())) for a, b in res.items()}


def gradient_form():
    """Phi_g for an in-plane spin = sum of squares of the deviatoric, skew and spherical parts of the 3x3 gradient."""
    a, b, c, e, al, be, ga = s.symbols('a b c e al be ga', real=True)
    g = s.Matrix([[a, b, 0], [c, e, 0], [0, 0, 0]])
    sph = g.trace() / 3 * s.eye(3)
    dev, skw = (g + g.T) / 2 - sph, (g - g.T) / 2
    N = lambda m: sum(q**2 for q in m)
    E = al * g.trace()**2 + be * (g * g).trace() + ga * N(g)
    return s.simplify(E - ((ga + be) * N(dev) + (ga - be) * N(skw) + (3 * al + be + ga) * N(sph)))


def polarization():
    """Identities that use only E[f,f1] = G Q1, E[f4,f] = G Q, E[f] = G Q + Pi, E[fi] = G Qi."""
    G, Q, Q1, Q4, P = s.symbols('G Q Q1 Q4 Pi')
    Ef = G * Q + P
    return (s.simplify((Ef - 2 * G * Q1 + G * Q1) - P - G * (Q - Q1)),
            s.simplify((Ef - 2 * G * Q + G * Q4) - P - G * (Q4 - Q)))


# ---------------------------------------------------------------- (B) tube
def tube(mu, k, ga, be, R, wall):
    """w = w(r), nu = v(r) e_theta; the wall law wall(spin, traction, vorticity) = 0 fixes the constant c. G = 1."""
    l = np.sqrt(k * (2 * mu + k) / (ga * (mu + k)))
    p = 1 / (2 * (2 * mu + k))
    v = lambda r, c: p * r + c * iv(1, l * r)
    dv = lambda r, c: p + c * l * (iv(0, l * r) - iv(1, l * r) / (l * r))
    dw = lambda r, c: -(r / 2 + k * v(r, c)) / (mu + k)
    t = lambda c: ga * dv(R, c) - be * v(R, c) / R
    c0 = p * R / iv(1, l * R)
    fun = lambda c: wall(v(R, c), t(c), -dw(R, c))
    xs = np.linspace(-6.0123, 6.0077, 241) * c0
    fs = [fun(c) for c in xs]
    x, g = np.polynomial.legendre.leggauss(200)
    r, g = R * (x + 1) / 2, g * R / 2
    out = []
    for i in range(240):
        if fs[i] * fs[i + 1] >= 0:
            continue
        c = brentq(fun, xs[i], xs[i + 1], xtol=1e-300, rtol=1e-13)
        V, dV, dW = v(r, c), dv(r, c), dw(r, c)
        Q = -np.pi * np.sum(g * r**2 * dW)
        P = 2 * np.pi * R * t(c) * v(R, c)
        E = 2 * np.pi * np.sum(g * r * ((mu + k) * dW**2 + 2 * k * V * dW + 2 * k * V**2 + ga * (dV**2 + V**2 / r**2) - 2 * be * V * dV / r))
        out.append((Q, P, abs(E - Q - P) / Q))
    return out


def tube_check(rng, cases=300):
    from paper_common import tube_muapp, lam
    npas = nact = bad = actout = 0
    res = closed = 0.0
    for _ in range(cases):
        k = 1.0
        mu, ga, R = rng.uniform(-.45, 3), 10**rng.uniform(-3, 0), rng.uniform(.3, 2)
        be = rng.uniform(-.95, .95) * ga
        q1 = tube(mu, k, ga, be, R, lambda v, t, o: v)[0][0]
        q4 = tube(mu, k, ga, be, R, lambda v, t, o: t)[0][0]
        qN = np.pi * R**4 / 8
        closed = max(closed, abs(qN / q1 / tube_muapp(mu, k, lam(mu, k, ga) * R) - 1))
        bad += not (mu + k / 2 <= qN / q4 * (1 + 1e-9) and q1 <= q4 and qN / q1 < mu + k)
        n, A = rng.uniform(-1, 1.2), 10**rng.uniform(-2, 3)
        for law in (lambda v, t, o: v - n * o, lambda v, t, o: t + A * v,
                    lambda v, t, o: t + A * v**3, lambda v, t, o: t + A * np.sign(v) * abs(v)**.5):
            for Q, P, e in tube(mu, k, ga, be, R, law):
                res = max(res, e)
                inside = q1 * (1 - 1e-9) <= Q <= q4 * (1 + 1e-9)
                if P <= 0:
                    npas += 1
                    bad += not inside
                else:
                    nact += 1
                    actout += not inside
                    bad += P < (q1 - Q) * (1 - 1e-9)       # wall must supply at least G (Q1 - Q)
    return npas, nact, actout, bad, res, closed


# ---------------------------------------------------------------- (C) finite elements
def assemble(x, y, keep, mu, k, al, be, ga):
    """Q1 elements on the tensor grid x, y; keep[i, j] = element used; coefficients scalar or (nx, ny) arrays.
    Returns A (3m x 3m), load F, wall node indices, arc-length weights of wall nodes, node numbering."""
    nx, ny = len(x) - 1, len(y) - 1
    num = -np.ones((nx + 1, ny + 1), int)
    I, J = np.nonzero(keep)
    for a in (0, 1):
        for b in (0, 1):
            num[I + a, J + b] = 0
    act = np.nonzero(num.ravel() == 0)[0]
    num.ravel()[act] = np.arange(len(act))
    m = len(act)
    hx, hy = np.diff(x)[I], np.diff(y)[J]
    c = [np.broadcast_to(np.asarray(q, float), (nx, ny))[I, J] for q in (mu, k, al, be, ga)]
    M1, K1, B1 = np.array([[2, 1], [1, 2]]) / 6, np.array([[1, -1], [-1, 1.]]), np.array([[-1, 1], [-1, 1.]]) / 2
    e = lambda coef, Y, X: coef[:, None, None] * np.kron(Y, X)      # local node = i + 2 j
    mu_, k_, al_, be_, ga_ = c
    Mk = e(k_ * hx * hy, M1, M1)
    Kxx = lambda q: e(q * hy / hx, M1, K1)
    Kyy = lambda q: e(q * hx / hy, K1, M1)
    Dx, Dy = e(k_ * hy, M1, B1), e(k_ * hx, B1, M1)                 # int N_i d N_j, times kappa
    Dxy = lambda q: e(q, B1, B1.T)                                  # int dx N_i dy N_j
    T = lambda q: np.swapaxes(q, 1, 2)
    sm = al_ + be_ + ga_
    Z = Dxy(al_) + T(Dxy(be_))
    blk = [[Kxx(mu_ + k_) + Kyy(mu_ + k_), -T(Dy), T(Dx)],
           [-Dy, 2 * Mk + Kxx(sm) + Kyy(ga_), Z],
           [Dx, T(Z), 2 * Mk + Kyy(sm) + Kxx(ga_)]]
    node = np.stack([num[I + a, J + b] for b in (0, 1) for a in (0, 1)], 1)
    r, cc, vv = [], [], []
    for p in range(3):
        for q in range(3):
            r.append(np.repeat(node, 4, 1).ravel() + p * m)
            cc.append(np.tile(node, (1, 4)).ravel() + q * m)
            vv.append(blk[p][q].reshape(len(I), 16).ravel())
    A = sp.csr_matrix((np.concatenate(vv), (np.concatenate(r), np.concatenate(cc))), shape=(3 * m, 3 * m))
    F = np.zeros(3 * m)
    np.add.at(F, node.ravel(), np.repeat(hx * hy / 4, 4))
    pad = np.pad(keep, 1)
    wt = np.zeros(m)
    for i, j in zip(I, J):                                          # wall edges = edges with one element
        for di, dj, ns, L in ((-1, 0, ((0, 0), (0, 1)), y[j + 1] - y[j]), (1, 0, ((1, 0), (1, 1)), y[j + 1] - y[j]),
                              (0, -1, ((0, 0), (1, 0)), x[i + 1] - x[i]), (0, 1, ((0, 1), (1, 1)), x[i + 1] - x[i])):
            if not pad[i + 1 + di, j + 1 + dj]:
                for a, b in ns:
                    wt[num[i + a, j + b]] += L / 2
    return A, F, np.flatnonzero(wt > 0), wt, num


def solve(A, F, fixed, extra=None, rows=None):
    """Zero values at 'fixed'; 'extra' = wall-law matrix added to A; rows = (ids, matrix) replaces equations."""
    M = A if extra is None else A + extra
    keep = np.setdiff1d(np.arange(A.shape[0]), fixed)
    if rows is not None:
        ids, L = rows
        D = np.ones(A.shape[0]); D[ids] = 0
        M = sp.diags(D) @ M + L
        F = F * D
    f = np.zeros(A.shape[0])
    f[keep] = splu(M.tocsr()[keep][:, keep].tocsc()).solve(F[keep])
    return f


def balance(A, F, wall, m, f, f1, f4):
    """Q, Pi (from the residual reactions on the free spin trace) and the largest residual of the two identities."""
    spin = np.r_[wall + m, wall + 2 * m]
    Pi = f[spin] @ (A @ f - F)[spin]
    Q, q1, q4 = F @ f, F @ f1, F @ f4
    E = lambda g: g @ (A @ g)
    r = max(abs(E(f - f1) - Pi - (Q - q1)), abs(E(f - f4) - Pi - (q4 - Q)), abs(E(f) - Q - Pi)) / q4
    return Q, Pi, r


def bc2_rows(N, h, m):
    """nu = n curl(w e_z) at the wall of the unit square by one-sided second-order differences (n = 1 matrix)."""
    D = sp.lil_matrix((N + 1, N + 1))
    D[0, :3] = np.array([-3, 4, -1]) / (2 * h)
    D[N, -3:] = np.array([1, -4, 3]) / (2 * h)
    I = sp.eye(N + 1)
    dx, dy = sp.kron(D, I), sp.kron(I, D)                           # numbering num = i (N+1) + j
    Z = sp.csr_matrix((m, m))
    return sp.bmat([[Z, None, None], [dy, Z, None], [-dx, None, Z]], format='csr')


def random_wall(rng, wall, wt, m, nonlocal_):
    """Dissipative wall law  traction = -(S + K) nu  with S >= 0 and K skew; nonlocal_ couples all wall nodes."""
    nb = len(wall)
    ids = np.r_[wall + m, wall + 2 * m]
    W = np.sqrt(np.r_[wt[wall], wt[wall]])
    scale = 10**rng.uniform(-3, 1.5)
    if nonlocal_:
        B = rng.normal(size=(2 * nb, 6))
        K = rng.normal(size=(2 * nb, 2 * nb)) / np.sqrt(nb)
        S = B @ B.T / nb + (K - K.T) + np.diag(rng.uniform(0, 1, 2 * nb))
    else:
        sk = rng.normal(size=nb) * 3
        S = np.diag(rng.uniform(0, 1, 2 * nb))
        S[np.arange(nb), nb + np.arange(nb)] += sk
        S[nb + np.arange(nb), np.arange(nb)] -= sk
    S = scale * W[:, None] * S * W[None, :]
    r, c = np.nonzero(S)
    return sp.csr_matrix((S[r, c], (ids[r], ids[c])), shape=(3 * m, 3 * m))


def fem_check(rng):
    bad, worst, npas = 0, 0.0, 0
    # value check against the finite-difference solver of the paper (Table 2: lambda a = 10, kappa/mu = 1, mu_R)
    lam = np.sqrt(1.5)
    v = []
    for N in (40, 80):
        g = np.linspace(0, 10 / lam, N + 1)
        A, F, wall, wt, num = assemble(g, g, np.ones((N, N), bool), 1., 1., 0., 0., 1.)
        m = num.size
        q = F @ solve(A, F, np.r_[wall, wall + m, wall + 2 * m])
        An = assemble(g, g, np.ones((N, N), bool), 1., 0., 0., 0., 0.)[0][:m, :m]
        fr = np.setdiff1d(np.arange(m), wall)
        v.append(F[fr] @ splu(An[fr][:, fr].tocsc()).solve(F[fr]) / q)
    log('  BC1 square, lambda a = 10, kappa/mu = 1: mu_app N=40 %.6f, N=80 %.6f, extrapolated %.6f; Table 2 gives mu_R = %.6f'
        % (v[0], v[1], v[1] + (v[1] - v[0]) / 3, 1.74491026 - 6.4e-5))
    log('  BC2 on the unit square (mesh convergence)')
    log('   mu kappa alpha beta gamma | n | N | Q1 | Q | Q4 | Pi/(GQ) | in [Q1,Q4]')
    for p in ((1., 1., 0., 0., .02), (-.2, 1., .003, -.007, .02)):
        for n in (.1, .25, .5, -.1):
            for N in (24, 48, 96):
                g = np.linspace(0, 1, N + 1)
                A, F, wall, wt, num = assemble(g, g, np.ones((N, N), bool), *p)
                m = num.size
                sid = np.r_[wall + m, wall + 2 * m]
                if n == .1:
                    f1, f4 = solve(A, F, np.r_[wall, sid]), solve(A, F, wall)
                    REF = globals().setdefault('_ref', {})
                    REF[(p, N)] = f1, f4
                f1, f4 = globals()['_ref'][(p, N)]
                L = bc2_rows(N, 1 / N, m)
                D = np.zeros(3 * m); D[sid] = 1
                f = solve(A, F, wall, rows=(sid, sp.diags(D) @ (sp.eye(3 * m) - n * L)))
                Q, P, r = balance(A, F, wall, m, f, f1, f4)
                inside = F @ f1 <= Q <= F @ f4
                worst = max(worst, r); npas += P <= 0
                bad += (P <= 0 and not inside)
                log('  ', p, '|', n, '|', N, '| %.6f | %.6f | %.6f | %+.4f |' % (F @ f1, Q, F @ f4, P / Q), inside)
    # random passive walls on the square and on the L-shaped section (re-entrant corner)
    N, cnt = 24, 0
    g = np.linspace(0, 1, N + 1)
    slip_bad = slipn = 0
    lo = hi = None
    for sec in ('square', 'L'):
        keep = np.ones((N, N), bool)
        if sec == 'L':
            keep[N // 2:, N // 2:] = False
        for _ in range(30):
            k = 1.
            mu, ga = rng.uniform(-.45, 3), 10**rng.uniform(-3, 0)
            be = rng.uniform(-.95, .95) * ga
            al = (-(be + ga) + 10**rng.uniform(-2, 1) * ga) / 3
            A, F, wall, wt, num = assemble(g, g, keep, mu, k, al, be, ga)
            m = A.shape[0] // 3
            sid = np.r_[wall + m, wall + 2 * m]
            f1, f4 = solve(A, F, np.r_[wall, sid]), solve(A, F, wall)
            An = assemble(g, g, keep, 1., 0., 0., 0., 0.)[0][:m, :m]
            fr = np.setdiff1d(np.arange(m), wall)
            qN = F[fr] @ splu(An[fr][:, fr].tocsc()).solve(F[fr])
            outer = mu + k / 2 <= qN / (F @ f4) * (1 + 1e-10) and qN / (F @ f1) < mu + k
            bad += not outer
            sols = [solve(A, F, wall, random_wall(rng, wall, wt, m, nl)) for nl in (False, True)]
            f, c3 = f4, 10**rng.uniform(0, 4)                       # cubic wall by Picard iteration
            for _it in range(12):
                a2 = np.zeros(3 * m)
                a2[sid] = c3 * np.tile(wt[wall] * (f[wall + m]**2 + f[wall + 2 * m]**2), 2)
                f = solve(A, F, wall, sp.diags(a2).tocsr())
            for f in sols + [f]:
                Q, P, r = balance(A, F, wall, m, f, f1, f4)
                worst = max(worst, r); cnt += 1; npas += P <= 0
                bad += not (P <= 0 and F @ f1 * (1 - 1e-10) <= Q <= F @ f4 * (1 + 1e-10))
            # passive Navier slip together with a random passive spin wall: only Q >= Q1 is claimed
            sl = np.zeros(3 * m); sl[wall] = wt[wall] * 10**rng.uniform(-1, 3)
            R = random_wall(rng, wall, wt, m, True) + sp.diags(sl)
            f = solve(A, F, np.array([], int), R)
            b = np.r_[wall, sid]
            Pt = f[b] @ (A @ f - F)[b]
            d = f - f1
            slip_bad += not (Pt <= 0 and F @ f >= F @ f1 and abs(d @ (A @ d) - Pt - F @ d) / (F @ f) < 1e-9)
            slipn += 1
    log('  random passive walls (local and nonlocal with skew part, cubic) on square and L section: %d solutions' % cnt)
    log('  all finite-element solutions with Pi <= 0: %d; violations of the ordering or of the outer bounds: %d' % (npas, bad))
    log('  largest residual of the three energy identities, relative to G Q4: %.1e' % worst)
    log('  passive slip + passive spin wall: %d cases, violations of Q >= Q1 or of G(Q-Q1) = E[f-f1] - Pi_tot: %d' % (slipn, slip_bad))
    return bad + slip_bad


if __name__ == '__main__':
    log('(A) symbolic residuals (constant coefficients)')
    sym = symbolic(False)
    for a, b in sym.items():
        log('  %-62s %s' % (a, b))
    log('  spin-gradient form minus its three squares                     ', gradient_form())
    log('  polarization identities                                        ', *polarization())

    X, Y, K, GA = s.symbols('x y k ga')
    f = s.Function('nz')(X, Y)
    # in-plane momentum with v = w e_z: -grad p' + kappa curl(nz e_z) = 0; its curl is -kappa Lap nz
    curl = s.diff(-K * s.diff(f, X), X) - s.diff(K * s.diff(f, Y), Y)
    log('  curl of the in-plane momentum + kappa Lap(nu_z)                ', s.simplify(curl + K * (s.diff(f, X, 2) + s.diff(f, Y, 2))))
    log('  => Lap(nu_z) = 0, and gamma Lap(nu_z) = 2 kappa nu_z gives nu_z = 0 for any wall condition')
    rng = np.random.default_rng(17229)
    log('(B) tube')
    npas, nact, out, badt, res, closed = tube_check(rng)
    log('  300 coefficient sets, four wall laws: passive solutions %d, active %d (outside [Q1,Q4]: %d)' % (npas, nact, out))
    log('  violations (ordering, outer bounds, active supply Pi >= G(Q1-Q)): %d; largest energy residual %.1e' % (badt, res))
    log('  BC1 value against the closed form (13): largest relative difference %.1e' % closed)
    log('(C) finite elements')
    badf = fem_check(rng)
    ok = badt == 0 and badf == 0 and all(b == 0 for b in sym.values()) and gradient_form() == 0
    log('RESULT:', 'PASS' if ok else 'FAIL')
    open('check_passive_wall_comparison_output.txt', 'w', encoding='utf-8').write('\n'.join(OUT) + '\n')
    sys.exit(0 if ok else 1)
