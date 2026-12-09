"""Covariance archives against a reference, in the form of the tables in tests/results.md: for each part (Gaussian;
non-Gaussian, the super-sample plus the connected part; total) and each probe (the first column of the archive's
rows: 0 and 1 shear, 2 galaxy-galaxy lensing, 3 clustering), the largest |fractional difference| on the diagonal;
and over the whole matrix, the largest |dC_ij| / sqrt(C_ii C_jj). Every entry counts (no mask). The archives are
those tests/cov_run.py writes, in real or in Fourier space.

Usage: python cov_spread.py <ref.npz> <name>=<other.npz> [<name>=<other.npz> ...]"""
import sys

import numpy as np

NAMES = {0: "shear (xi+ in real space)", 1: "shear (xi-)", 2: "ggl", 3: "clustering"}
PARTS = {"Gaussian": ("gaussian",), "non-Gaussian": ("ssc", "cng"), "total": ("total",)}


def main(ref_file, specs):
    ref = np.load(ref_file)
    per_row = ref["gaussian"].shape[0] // len(ref["rows"])
    probe = np.repeat(ref["rows"][:, 0], per_row)
    probes = sorted(set(probe))
    print(f"| comparison | part | {' | '.join(NAMES[p] for p in probes)} |")
    print("|---|---|" + "---|" * len(probes))
    whole = []
    for spec in specs:
        name, path = spec.split("=")
        other = np.load(path)
        for part, keys in PARTS.items():
            a, b = (np.diag(sum(x[k] for k in keys)) for x in (other, ref))
            vals = [np.max(np.abs(a[probe == p] / b[probe == p] - 1)) for p in probes]
            print(f"| {name} | {part} | " + " | ".join(f"{v:.1e}" for v in vals) + " |")
        t, r = other["total"], ref["total"]
        d = np.sqrt(np.diag(r))
        whole.append(f"{name}: max |dC_ij|/sqrt(C_ii C_jj) = {np.max(np.abs(t - r) / np.outer(d, d)):.1e}")
    print()
    print("\n".join(whole))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
