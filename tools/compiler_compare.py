"""The C's spread across compilers and flags: each build's DC1 products against the reference build's
(c-default).
- Real-space vector (tools/cc_vec.py's real_<v>.npy): Delta chi^2 under DC1's real covariance on the mask's kept
  entries, the largest |difference| in error bars, and the largest relative difference.
- Fourier vector (tests/fourier_dv.py's fourier_<v>.npz, keys limber and nonlimber): the same under DC1's Fourier
  covariance and mask (in the build folder: challenge_lfs/fourier/cov_dc1.npy, roman_cpip_data_challenge/
  data_challenge1_fourier_medium/dc1.mask).
- Covariance (tests/cov_run.py's <prefix>_<v>.npz): element by element (largest relative difference over the elements
  above 1e-6 of the matrix's largest, per part: gaussian, ssc, cng, total), and by the effect on a chi^2: 200
  vectors drawn from N(0, C_ref) (seed 1), each one's chi^2 under C_ref and under C_v; the largest |difference|
  and the mean chi^2 beside it.
Each file sits in the out folder, named for its variant (the C build's folder name without "c-"); the reference's
are real_default.npy, fourier_default.npz, and <prefix>_default.npz. The build folder is tests/driver.py's.
Usage: python compiler_compare.py <repo> <out folder> <cov prefix> <variant> [variant ...]"""
import os
import sys

import numpy as np

repo, O, pre, variants = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
sys.path.insert(0, os.path.join(repo, "tests"))
from driver import BUILD as B  # noqa: E402
REF = "default"


def dchi2(a, b, C, mask):
    d = (a - b)[mask]
    Cm = C[np.ix_(mask, mask)]
    s = np.sqrt(np.diag(Cm))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(b[mask] != 0, np.abs(d / b[mask]), 0.0)
    return float(d @ np.linalg.solve(Cm, d)), float(np.abs(d / s).max()), float(rel.max())


mask_r = np.loadtxt(os.path.join(B, "dc1_real", "dc1.mask"))[:, 1] > 0
C_r = np.load(os.path.join(B, "dc1_real", "cov_dc1.npy"))
mask_f = np.loadtxt(os.path.join(B, "roman_cpip_data_challenge", "data_challenge1_fourier_medium",
                                 "dc1.mask"))[:, 1] > 0
C_f = np.load(os.path.join(B, "challenge_lfs", "fourier", "cov_dc1.npy"))
ref_r = np.load(os.path.join(O, f"real_{REF}.npy"))
ref_f = np.load(os.path.join(O, f"fourier_{REF}.npz"))
ref_c = np.load(os.path.join(O, f"{pre}_{REF}.npz"))
rng = np.random.default_rng(1)
Cref = ref_c["total"]
draws = rng.multivariate_normal(np.zeros(Cref.shape[0]), Cref, size=200, method="eigh")
chi_ref = np.einsum("ij,ij->i", draws, np.linalg.solve(Cref, draws.T).T)
for v in variants:
    print(f"== {v} against {REF}")
    a = np.load(os.path.join(O, f"real_{v}.npy"))
    same = "same bytes" if a.tobytes() == ref_r.tobytes() else "differs"
    x, s, r = dchi2(a, ref_r, C_r, mask_r)
    print(f"  real vector ({same}): Delta chi2 {x:.3e}; max |d|/sigma {s:.3e}; max rel {r:.3e}")
    f = np.load(os.path.join(O, f"fourier_{v}.npz"))
    for key in ("limber", "nonlimber"):
        same = "same bytes" if f[key].tobytes() == ref_f[key].tobytes() else "differs"
        x, s, r = dchi2(f[key], ref_f[key], C_f, mask_f)
        print(f"  Fourier vector, {key} ({same}): Delta chi2 {x:.3e}; max |d|/sigma {s:.3e}; max rel {r:.3e}")
    c = np.load(os.path.join(O, f"{pre}_{v}.npz"))
    parts = []
    for key in ("gaussian", "ssc", "cng", "total"):
        b, t = ref_c[key], c[key]
        sel = np.abs(b) > 1e-6 * np.abs(b).max()
        same = "same bytes" if b.tobytes() == t.tobytes() else ""
        parts.append(f"{key} {np.abs(t[sel] / b[sel] - 1).max():.2e}{' (' + same + ')' if same else ''}")
    print("  covariance, largest relative difference: " + "; ".join(parts))
    chi_v = np.einsum("ij,ij->i", draws, np.linalg.solve(c["total"], draws.T).T)
    print(f"  covariance's effect on chi2 ({Cref.shape[0]} entries, 200 draws): largest |chi2_v - chi2_ref| "
          f"{np.abs(chi_v - chi_ref).max():.3e}, mean chi2 {chi_ref.mean():.1f}")
