"""Compare two Fourier-space data vectors (fourier_dv.py outputs, key 'limber', or a .modelvector),
block by block (C_EE 540, C_gs 930, C_gg 120) on the challenge mask's kept entries.

Usage: python compare_fourier.py <a> <b> <mask> [label]
"""
import sys

import numpy as np

BLOCKS = [("C_EE", 0, 540), ("C_gs", 540, 1470), ("C_gg", 1470, 1590)]


def read(f):
    if f.endswith(".npz"):
        d = np.load(f)
        return d["limber"] if "limber" in d else d["base"]
    return np.loadtxt(f)[:, 1]


def main(fa, fb, fmask, label=""):
    a, b, mask = read(fa), read(fb), np.loadtxt(fmask)[:, 1] > 0
    for name, i0, i1 in BLOCKS:
        k = mask[i0:i1]
        x, y = a[i0:i1][k], b[i0:i1][k]
        fr = np.abs(x/y - 1)
        print(f"{label}\t{name}\t{k.sum()}\tmax {fr.max():.3e}\tmedian {np.median(fr):.3e}\tidentical {np.sum(x == y)}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
