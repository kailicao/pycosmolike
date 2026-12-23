"""Two codes' covariances compared without a data vector: the trace measure and the eigenvalues, with and without scale
cuts, at each point; and, between two points, the change of one code's covariance against the change of the other's.

For a covariance C and its reference C0 on the N entries kept, the generalized eigenvalues of (C, C0) are the ratios of
the two variances along the directions that decorrelate both: Their extremes bound the relative error of any
chi^2 and of any parameter's variance. The trace measure is tr(C^-1 C0)/N - 1, the mean relative change of the
chi^2 of data drawn from C0. Both are zero (the ratios one) where the codes agree.

For two points a and b, the change is dC = C(b) - C(a), whitened by the reference at a: The table gives the largest
element of dC - dC0 and of dC0, each in units of sqrt(C0_ii C0_jj), and the ratio of the two Frobenius norms of the
whitened matrices, the relative error of the change as a whole.

Usage: python cov_measures.py <mask file, or -> <reference folder> <folder> <point> [<point> ...]
    Each folder holds <point>.npz with a part "total"; the changes are from the first point to each of the others.
"""
import os
import sys

import numpy as np
from scipy.linalg import cholesky, eigvalsh, solve_triangular

if len(sys.argv) < 5:
    sys.exit(__doc__)
mask_file, reference, folder, *points = sys.argv[1:]


def total(where, point):
    with np.load(os.path.join(where, f"{point}.npz")) as archive:
        return archive["total"]


ref = {point: total(reference, point) for point in points}
other = {point: total(folder, point) for point in points}
size = len(ref[points[0]])
cuts = {"every entry": np.ones(size, bool)}
if mask_file != "-":
    cuts["scale cuts"] = np.loadtxt(mask_file)[:, 1] > 0.5

print("| Point | Entries | tr(C^-1 C0)/N - 1 | Eigenvalues of (C, C0), minus 1: smallest | largest |")
print("|---|---|---|---|---|")
for point in points:
    for name, keep in cuts.items():
        block = np.ix_(keep, keep)
        ratios = eigvalsh(other[point][block], ref[point][block])
        print(f"| {point} | {name}, {keep.sum()} | {np.mean(1/ratios) - 1:.2e} | {ratios[0] - 1:.2e} "
              f"| {ratios[-1] - 1:.2e} |")

if len(points) > 1:
    print("\n| Change | Entries | Largest element of the change | Largest difference between the codes' | "
          "Relative, whole matrix |")
    print("|---|---|---|---|---|")
for point in points[1:]:
    first = points[0]
    for name, keep in cuts.items():
        block = np.ix_(keep, keep)
        base = ref[first][block]
        change = ref[point][block] - base
        error = other[point][block] - other[first][block] - change
        bars = np.sqrt(np.diag(base))
        lower = cholesky(base, lower=True)
        norms = [np.linalg.norm(solve_triangular(lower, solve_triangular(lower, m, lower=True).T, lower=True))
                 for m in (error, change)]
        print(f"| {first} to {point} | {name}, {keep.sum()} | {np.max(np.abs(change)/np.outer(bars, bars)):.3g} "
              f"| {np.max(np.abs(error)/np.outer(bars, bars)):.1e} | {norms[0]/norms[1]:.1e} |")
