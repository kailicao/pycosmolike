"""The effect of a covariance's difference on a chi^2: 1,000 vectors d drawn from N(0, C_ref) (seed 1), with
chi^2 = d C^-1 d under the reference's total covariance and under each other archive's; prints the largest
|chi^2 difference| and the largest relative one. The archives are those tests/cov_run.py writes.

Usage: python cov_chi2.py <ref.npz> <name>=<other.npz> [<name>=<other.npz> ...]"""
import sys

import numpy as np


def main(ref_file, specs):
    ref = np.load(ref_file)["total"]
    draws = (np.linalg.cholesky(ref) @ np.random.default_rng(1).standard_normal((ref.shape[0], 1000))).T
    chi2_ref = np.einsum("ij,ij->i", draws, np.linalg.solve(ref, draws.T).T)
    for spec in specs:
        name, path = spec.split("=")
        chi2 = np.einsum("ij,ij->i", draws, np.linalg.solve(np.load(path)["total"], draws.T).T)
        print(f"{name}: largest |delta chi2| {np.abs(chi2 - chi2_ref).max():.2e} (chi2 about "
              f"{np.median(chi2_ref):.0f}); relative {np.max(np.abs(chi2 / chi2_ref - 1)):.2e}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
