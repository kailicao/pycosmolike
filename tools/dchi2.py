"""Delta chi^2 between two DC1 masked vectors under DC1's covariance, as pycosmolike's tests/chi2.py takes it (the
mask's kept entries, the whole vector and each block's sub-matrix alone), with the largest |difference| in units of
the error bar (the square root of the covariance's diagonal) and the largest relative difference, per block.
The build folder is tests/driver.py's (PYCOSMOLIKE_BUILD), with the challenge's dataset in dc1_real/.
Usage: python dchi2.py <repo> <a.npy> <b.npy> [label]"""
import os
import sys

import numpy as np

repo, fa, fb = sys.argv[1:4]
label = sys.argv[4] if len(sys.argv) > 4 else ""
sys.path.insert(0, os.path.join(repo, "tests"))
from chi2 import load_cov  # noqa: E402
from compare import BLOCKS  # noqa: E402
from driver import BUILD as B  # noqa: E402

a, b = np.load(fa), np.load(fb)
mask = np.loadtxt(os.path.join(B, "dc1_real", "dc1.mask"))[:, 1] > 0
C = load_cov(os.path.join(B, "dc1_real", "cov_dc1"), a.size)
d = a - b
sig = np.sqrt(np.diag(C))
for name, i0, i1 in [("all", 0, a.size)] + BLOCKS:
    k = np.zeros(a.size, bool)
    k[i0:i1] = mask[i0:i1]
    Ck = C[np.ix_(k, k)]
    rel = np.abs(d[k]) / np.where(b[k] != 0, np.abs(b[k]), np.inf)
    print(f"{label}\t{name}\tkept {k.sum()}\tDelta chi2 = {d[k] @ np.linalg.solve(Ck, d[k]):.4e}"
          f"\tmax |d|/sigma = {np.max(np.abs(d[k]) / sig[k]) if k.any() else 0:.3e}"
          f"\tmax |d|/|b| = {rel.max() if k.any() else 0:.3e}")
