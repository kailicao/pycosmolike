"""Covariances against a reference, part by part (gaussian, ssc, cng, total): the largest relative difference over
the elements above 1e-6 of the matrix's largest, and the median over those elements ("same bytes" where a part is
identical); and the effect on a chi^2: 200 vectors drawn from N(0, C_ref) (seed 1), the largest |chi2 - chi2_ref|
under each covariance, with the mean chi^2 beside it. The archives are those tests/cov_run.py writes, and
tests/cov.py on the branch `main`.
Usage: python cov_compare.py <ref.npz> <other.npz> [other.npz ...]"""
import sys

import numpy as np

ref = np.load(sys.argv[1])
rng = np.random.default_rng(1)
C = ref["total"]
draws = rng.multivariate_normal(np.zeros(C.shape[0]), C, size=200, method="eigh")
chi_ref = np.einsum("ij,ij->i", draws, np.linalg.solve(C, draws.T).T)
for f in sys.argv[2:]:
    c = np.load(f)
    parts = []
    for key in ("gaussian", "ssc", "cng", "total"):
        b, t = ref[key], c[key]
        if b.tobytes() == t.tobytes():
            parts.append(f"{key} same bytes")
            continue
        sel = np.abs(b) > 1e-6 * np.abs(b).max()
        r = np.abs(t[sel] / b[sel] - 1)
        parts.append(f"{key} max {r.max():.2e}, median {np.median(r):.1e}")
    chi = np.einsum("ij,ij->i", draws, np.linalg.solve(c["total"], draws.T).T)
    print(f"{f}: " + "; ".join(parts)
          + f"; chi2 effect max {np.abs(chi - chi_ref).max():.3e} (mean chi2 {chi_ref.mean():.1f})")
