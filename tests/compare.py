"""Compare two real-space 3x2pt data vectors, block by block, on the mask's kept entries.

Blocks (2115 entries): xi_+ (36 pairs x 15), xi_- (36 x 15), gamma_t (61 x 15), w (8 x 15).
A reference may be a .npy, a .npz (key 'base', the Fisher paper's model vector) or a
two-column .modelvector. Fractional differences |a/b - 1| are reported as max and median;
entries with |b| below 1e-3 of the block's largest |b| are left out of the fractional
measures (near-zero entries), and the max absolute difference over that scale is given too.

Usage: python compare.py <a> <b> <mask> [label]
"""
import sys

import numpy as np

BLOCKS = [("xi+", 0, 540), ("xi-", 540, 1080), ("gammat", 1080, 1995), ("w", 1995, 2115)]


def read(f):
    if f.endswith(".npy"):
        return np.load(f)
    if f.endswith(".npz"):
        return np.load(f)["base"]
    return np.loadtxt(f)[:, 1]


def stats(a, b, mask):
    rows = []
    for name, i0, i1 in BLOCKS:
        k = mask[i0:i1] > 0
        x, y = a[i0:i1][k], b[i0:i1][k]
        scale = np.max(np.abs(y))
        ok = np.abs(y) > 1e-3*scale
        fr = np.abs(x[ok]/y[ok] - 1)
        rows.append((name, int(k.sum()), fr.max(), np.median(fr), np.max(np.abs(x - y))/scale))
    return rows


def main(fa, fb, fmask, label=""):
    a, b, mask = read(fa), read(fb), np.loadtxt(fmask)[:, 1]
    for f, v in ((fa, a), (fb, b)):
        if not np.all(np.isfinite(v)):
            sys.exit(f"{f}: {np.sum(~np.isfinite(v))} entries that are not finite")
    for name, n, mx, med, ab in stats(a, b, mask):
        print(f"{label}\t{name}\t{n}\tmax {mx:.3e}\tmedian {med:.3e}\tmax|diff|/max|b| {ab:.3e}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
