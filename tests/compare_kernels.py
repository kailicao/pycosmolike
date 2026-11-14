"""Compare two cov_kernels.py outputs, kernel by kernel.

For each array: the largest |a - b| over max |b| (the scale of the array), the largest fractional
difference over entries above 1e-6 of that scale, and the count of bit-identical entries.

Usage: python compare_kernels.py <a.npz> <b.npz> [label]
"""
import sys

import numpy as np


def main(fa, fb, label=""):
    a, b = np.load(fa), np.load(fb)
    for k in b.files:
        x, y = np.ravel(a[k]), np.ravel(b[k])
        scale = np.max(np.abs(y))
        ok = np.abs(y) > 1e-6*scale
        fr = np.max(np.abs(x[ok]/y[ok] - 1)) if ok.any() else 0.0
        print(f"{label}\t{k}\t{y.size}\tmax|diff|/scale {np.max(np.abs(x - y))/scale:.2e}\t"
              f"max frac {fr:.2e}\tidentical {np.sum(x == y)}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
