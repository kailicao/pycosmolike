"""The two plain loops that a kernel hands its rejected cases to compute instead of stopping.

In `_translated/cosmolike/cosmo2D.py`'s `cfftlog_ells_p2`, the kernel of the Gamma-function table hands a
non-finite argument to the plain loop: The loop is run on the arguments of DC1's real-space vector at accuracy boost 2
(where the sine of the reflection formula overflows), with the kernel turned off, and must give the kernel's projected
functions bit for bit; then, with one frequency made NaN, where the kernel itself hands over, it must run. In `_translated/cosmolike/covariances/assembly_cov.py`'s `gaussian_matrix_cov`, an
input that fails the kernel's checks goes to the plain loop: With the checks turned off, the loop must give the
kernel's matrix bit for bit, in real space and in Fourier space, on a small made-up case; and a negative noise must
stop the program as the C does (`SystemExit`, after the error that names the check).

Usage: python plain_loops.py <repo>   (prints PASS or the failures; exit status 1 on a failure)
"""
import copy
import json
import os
import sys

import numpy as np

repo = sys.argv[1]
sys.path.insert(0, repo)
from pycosmolike import Config, Model  # noqa: E402
from pycosmolike.twopoint import two_point  # noqa: E402
from pycosmolike._translated.cosmolike import cosmo2D  # noqa: E402
from pycosmolike._translated.cosmolike.covariances import assembly_cov  # noqa: E402

B = os.environ["PYCOSMOLIKE_DATA"]
failures = []


def check(name: str, ok: bool) -> None:
    print(f"{name}: {'ok' if ok else 'FAILED'}", flush=True)
    if not ok:
        failures.append(name)


# 1. cfftlog_ells_p2: the arguments of the first phase 2 of DC1's real-space vector at accuracy boost 2.
calls = []
inverse = two_point.kernels.fftlog.inverse


def keep(*args):
    if not calls:
        calls.append(copy.deepcopy(args))
    return inverse(*args)


two_point.kernels.fftlog.inverse = keep
config = Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset", accuracy={"accuracy_boost": 2.0})
model = Model.from_config(config)
model.update(json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json"))),
             dict(np.load(os.path.join(B, "camb_dc1_real_ml.npz"))))
model.compute_data_vector()
two_point.kernels.fftlog.inverse = inverse
args = calls[0]
cfg, eta_m, N, ks, ke = args[2], args[7], args[8], args[10], args[11]
SIZE2 = args[15]
imag = max(abs(np.pi*0.5*(ke + 5 + eta_m[j, :int(N[j, 2])//2 + 1])).max() for j in range(SIZE2))
check(f"the reflection's sine overflows on these arguments (|Im pi a| up to {imag:.0f}, above 711.5)", imag > 711.5)


def p2(arguments, kernel=True):
    a = copy.deepcopy(arguments)
    cosmo2D._CFFTLOG_ELLS_P2_GL_KEPT.clear()
    kept = cosmo2D._cfftlog_ells_p2_gl_nb
    if not kernel:
        cosmo2D._cfftlog_ells_p2_gl_nb = lambda *x: False
    try:
        cosmo2D.cfftlog_ells_p2(*a)
    finally:
        cosmo2D._cfftlog_ells_p2_gl_nb = kept
    return np.asarray(a[5], dtype=float)


with_kernel, plain = p2(args), p2(args, kernel=False)
check("cfftlog_ells_p2's plain loop gives the kernel's projected functions bit for bit",
      bool(np.array_equal(with_kernel, plain, equal_nan=True)))
nan_args = list(copy.deepcopy(args))
nan_args[7] = np.array(eta_m, copy=True)
nan_args[7][0, 1] = np.nan
try:
    with np.errstate(invalid="ignore", divide="ignore"):
        p2(tuple(nan_args))
    check("cfftlog_ells_p2 with a NaN frequency runs the plain loop to the end", True)
except Exception as e:  # noqa: BLE001
    check(f"cfftlog_ells_p2 with a NaN frequency runs the plain loop to the end ({type(e).__name__}: {e})", False)

# 2. gaussian_matrix_cov: a made-up case of 3 fields (1 lens, 2 sources), 4 observables, 3 bins, 40 multipoles.
rng = np.random.default_rng(1)
nell, nfield, nbin, ell_min = 40, 3, 3, 2
ell = ell_min + np.arange(nell)
amp = rng.uniform(0.5, 2.0, (nfield, nfield))
spectra = np.array([(amp[a] + amp[a].T)[b]*1e-9/(1 + ell/100.)**2 for a in range(nfield) for b in range(nfield)])
noise = np.array([3e-9, 1e-8, 2e-8])


def matrix(rows, realspace, checks=True, noise=noise, b_spectra=None):
    nobs = len(rows)//3
    kernels = rng.uniform(0, 1, ((4 if realspace else 1)*nbin, nell))
    out = np.zeros((nobs*nbin, nobs*nbin))
    kept = assembly_cov._gaussian_matrix_cov_checks
    if not checks:
        assembly_cov._gaussian_matrix_cov_checks = lambda *x: False
    try:
        assembly_cov.gaussian_matrix_cov(nell, nfield, nobs, nbin, np.array(rows, dtype=np.int32), spectra, b_spectra,
                                         noise, kernels, ell_min, 0.5, np.array([1e-7, 2e-7, 4e-7]) if realspace
                                         else None, realspace, out)
    finally:
        assembly_cov._gaussian_matrix_cov_checks = kept
    return out


for realspace, rows, name in ((1, [0, 1, 1, 1, 1, 2, 2, 0, 1, 3, 0, 0], "real space"),
                              (0, [0, 1, 1, 0, 1, 2, 0, 0, 1, 0, 0, 0], "Fourier space")):
    state = rng.bit_generator.state
    with_kernel = matrix(rows, realspace)
    rng.bit_generator.state = state
    plain = matrix(rows, realspace, checks=False)
    check(f"gaussian_matrix_cov's plain loop gives the kernel's matrix bit for bit, {name}",
          plain.tobytes() == with_kernel.tobytes())
try:
    matrix([2, 0, 1, 2, 0, 2], 1, noise=np.array([3e-9, -1e-8, 2e-8]))
    check("gaussian_matrix_cov with a negative noise stops as the C does", False)
except SystemExit:
    check("gaussian_matrix_cov with a negative noise stops as the C does", True)
except Exception as e:  # noqa: BLE001
    check(f"gaussian_matrix_cov with a negative noise stops as the C does ({type(e).__name__}: {e})", False)

print("PASS" if not failures else f"FAILED: {len(failures)}")
sys.exit(1 if failures else 0)
