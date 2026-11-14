"""Compare a data vector made with cosmolike_version "dc1" with the 2025 references.

The references, both at the Fisher paper's maximum-likelihood points (params/dc1_*_ml.json):
- the Fisher paper's own model vectors (cpip-fisher-2025, cocoa_dvcalc/dc1_{real,fourier}_v1.npz, key 'base');
- the June 2025 C code (CoCoA aa1530b2 with cocoa_roman_real 8a13be5 or cocoa_roman_fourier 407a35a), built in the
  build folder's trace/ and run with CAMB 1.5.9 on the 2025 likelihoods' inputs (trace/out/c25real_c159.npy,
  trace/out/c25F_c159.npy), which equal the paper's vectors to 7e-14.
For each: Delta chi^2 under the challenge's covariance, over the challenge mask's kept entries, for the whole vector
and per block (each block under its own sub-covariance), and the maximum fractional difference per block (entries
below 1e-3 of the block's largest |value| left out, as in compare.py).

Usage: python dc1_compare.py <real|fourier> <vector (.npy, or fourier_dv.py's .npz)> [label]
"""
import os
import sys

import numpy as np

from chi2 import load_cov
from driver import BUILD

PAPER = os.path.join(BUILD, "cpip-fisher-2025", "cocoa_dvcalc", "dc1_{}_v1.npz")
SPACES = {
    "real": dict(blocks=[("xi+", 0, 540), ("xi-", 540, 1080), ("gammat", 1080, 1995), ("w", 1995, 2115)],
                 mask=os.path.join(BUILD, "dc1_real", "dc1.mask"),
                 cov=os.path.join(BUILD, "challenge_lfs", "real", "cov_dc1"),
                 c2025=os.path.join(BUILD, "trace", "out", "c25real_c159.npy")),
    "fourier": dict(blocks=[("C_EE", 0, 540), ("C_gs", 540, 1470), ("C_gg", 1470, 1590)],
                    mask=os.path.join(BUILD, "fourier", "dc1_fourier", "dc1.mask"),
                    cov=os.path.join(BUILD, "challenge_lfs", "fourier", "cov_dc1"),
                    c2025=os.path.join(BUILD, "trace", "out", "c25F_c159.npy")),
}


def read(f):
    if f.endswith(".npz"):
        d = np.load(f)
        return d["limber"] if "limber" in d else d["base"]
    return np.load(f)


def compare(a, b, mask, C, blocks):
    """Rows (block, kept entries, Delta chi^2, max |frac|) for the whole vector and each block."""
    d = a - b
    rows = []
    for name, i0, i1 in [("all", 0, a.size)] + blocks:
        k = np.zeros(a.size, bool)
        k[i0:i1] = mask[i0:i1]
        x2 = d[k] @ np.linalg.solve(C[np.ix_(k, k)], d[k])
        y = b[k]
        ok = np.abs(y) > 1e-3*np.max(np.abs(y))
        rows.append((name, int(k.sum()), x2, np.max(np.abs(a[k][ok]/y[ok] - 1))))
    return rows


def main(space, vec, label=""):
    s = SPACES[space]
    a = read(vec)
    mask = np.loadtxt(s["mask"])[:, 1] > 0
    C = load_cov(s["cov"], a.size)
    for ref_name, ref in (("paper", PAPER.format(space)), ("C 2025", s["c2025"])):
        for name, n, x2, fr in compare(a, read(ref), mask, C, s["blocks"]):
            print(f"{label}\tvs {ref_name}\t{name}\t{n}\tDelta chi2 {x2:.4g}\tmax |frac| {fr:.3g}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
