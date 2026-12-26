"""Square duct on a uniform grid: separate implementation of the benchmark of Table 2, second row.

mu = kappa = gamma = 1, alpha + beta = 0, lambda a = 10, BC1 wall, G = 1. Central differences on N x N intervals.
Output: check_square_uniform_grid_output.txt
"""
import os
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

out, val = [], []
for N in (40, 80, 160):
    a = 10 / np.sqrt(1.5)                 # lambda^2 = 3/2
    h, n = a / N, N - 1
    I = sp.eye(n)
    T = sp.diags([-1., 2., -1.], [-1, 0, 1], (n, n)) / h**2
    D = sp.diags([-1., 1.], [-1, 1], (n, n)) / (2*h)
    X, Y = sp.kron(I, D), sp.kron(D, I)
    L = (sp.kron(I, T) + sp.kron(T, I)).tocsc()
    H = L + 2*sp.eye(n*n)
    A = sp.bmat([[2*L, Y, -X], [-Y, H, None], [X, None, H]], format="csc")
    f = np.ones(n*n)
    w = spsolve(A, np.r_[f, 0*f, 0*f])[:n*n]
    z = spsolve(L, f)
    val.append(z.sum() / w.sum())
    out.append(f"N = {N:4d}   mu_app = {val[-1]:.9f}")
rich = (4*val[2] - val[1]) / 3
ref = (4*1.74491026 - 1.74510301) / 3     # clustered grid, Table 2
out += [f"observed order {np.log2((val[0]-val[1])/(val[1]-val[2])):.3f}",
        f"Richardson, uniform grid   {rich:.9f}", f"Richardson, clustered grid {ref:.9f}", f"difference {rich-ref:.2e}"]
print("\n".join(out))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_square_uniform_grid_output.txt"), "w").write("\n".join(out) + "\n")
