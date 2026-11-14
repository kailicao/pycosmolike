"""chi^2 of a data-vector difference under the challenge's covariance, on the mask's kept entries.

Reads a CosmoCov 10-column file (i, j, theta_i, theta_j, bins..., Gaussian, non-Gaussian),
caches the total matrix as .npy beside it, and prints Delta chi^2 = d^T C^{-1} d, for all
probes and per block (each block's sub-matrix alone).

Usage: python chi2.py <a> <b> <mask> <cov file> [label]
"""
import os
import sys

import numpy as np

from compare import BLOCKS, read


def load_cov(f, n):
    cache = f + ".npy"
    if os.path.exists(cache):
        return np.load(cache)
    t = np.loadtxt(f, usecols=(0, 1, 8, 9))
    i, j = t[:, 0].astype(int), t[:, 1].astype(int)
    i0 = i.min()
    C = np.zeros((n, n))
    C[i - i0, j - i0] = t[:, 2] + t[:, 3]
    C[j - i0, i - i0] = t[:, 2] + t[:, 3]
    np.save(cache, C)
    return C


def main(fa, fb, fmask, fcov, label=""):
    a, b, mask = read(fa), read(fb), np.loadtxt(fmask)[:, 1] > 0
    C = load_cov(fcov, a.size)
    d = a - b
    out = [("all", 0, a.size)] + BLOCKS
    for name, i0, i1 in out:
        k = np.zeros(a.size, bool)
        k[i0:i1] = mask[i0:i1]
        Ck = C[np.ix_(k, k)]
        print(f"{label}\t{name}\tDelta chi2 = {d[k] @ np.linalg.solve(Ck, d[k]):.4e}")


if __name__ == "__main__":
    main(*sys.argv[1:6])
