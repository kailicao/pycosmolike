"""Compare a covariance from cov_run.py with another, or with the challenge's CosmoCov file.

Per probe block of the diagonal (xi+, xi-, gammat, w), on the mask's kept entries: the
fractional differences of the Gaussian part, of the non-Gaussian part (SSC + connected), and of
the total, as max / median; and, for the whole kept matrix, the largest difference of the total
in units of the diagonal, max |dC_ij| / sqrt(C_ii C_jj).

Usage: python cov_compare.py <a.npz> <b.npz | CosmoCov file> <mask> [label]
"""
import sys

import numpy as np

from compare import BLOCKS


def parts(f, n=2115):
    if f.endswith(".npz"):
        d = np.load(f)
        return d["gaussian"], d["ssc"] + d["cng"]
    t = np.loadtxt(f, usecols=(0, 1, 8, 9))
    i, j = t[:, 0].astype(int), t[:, 1].astype(int)
    G, N = np.zeros((n, n)), np.zeros((n, n))
    for M, col in ((G, 2), (N, 3)):
        M[i, j] = t[:, col]
        M[j, i] = t[:, col]
    return G, N


def main(fa, fb, fmask, label=""):
    (Ga, Na), (Gb, Nb) = parts(fa), parts(fb)
    mask = np.loadtxt(fmask)[:, 1] > 0
    Ta, Tb = Ga + Na, Gb + Nb
    for name, i0, i1 in BLOCKS:
        k = np.zeros(mask.size, bool)
        k[i0:i1] = mask[i0:i1]
        out = []
        for A, B in ((Ga, Gb), (Na, Nb), (Ta, Tb)):
            a, b = np.diag(A)[k], np.diag(B)[k]
            fr = np.abs(a/b - 1)
            out.append(f"{fr.max():.2e} / {np.median(fr):.2e}")
        print(f"{label}\t{name}\tdiag G {out[0]}\tNG {out[1]}\ttotal {out[2]}")
    s = np.sqrt(np.diag(Tb)[mask])
    dT = np.abs(Ta - Tb)[np.ix_(mask, mask)]/np.outer(s, s)
    print(f"{label}\tall\tmax |dC_ij|/sqrt(C_ii C_jj) = {dT.max():.2e}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
